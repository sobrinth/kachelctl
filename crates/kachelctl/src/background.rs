//! `kachelctl start` / `stop` / `logs`: `serve` in the background as a transient systemd user unit.
//!
//! No PID files or self-daemonizing (systemd-ready supervisor ADR): `start` runs the same `kachelctl serve`
//! under `systemd-run --user` with `Type=notify`, so it returns once the supervisor reports READY (model loaded,
//! `/health` OK) and fails with the log if the start fails. `stop` is `systemctl --user stop` (SIGTERM to the
//! supervisor, which shuts llama-server down), logs are in journald.

use std::process::{Command, ExitCode, Stdio};

use config::Config;
use nu_ansi_term::{Color, Style};
use tracing::info;

use crate::serve::ServeArgs;
use crate::{Error, Result};

pub const UNIT: &str = "kachelctl-serve";

/// `active`, `activating`, `deactivating`, `failed`, `inactive` (also when systemd is not reachable).
pub fn unit_state() -> String {
    Command::new("systemctl")
        .args(["--user", "is-active", UNIT])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|_| "inactive".into())
}

/// What the unit runs, from its description (`kachelctl serve <what>`).
pub fn unit_description() -> Option<String> {
    let out = Command::new("systemctl")
        .args(["--user", "show", UNIT, "-p", "Description", "--value"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!text.is_empty()).then_some(text)
}

pub async fn start(cfg: &Config, args: ServeArgs) -> Result<ExitCode> {
    let state = unit_state();
    if matches!(state.as_str(), "active" | "activating" | "reloading") {
        return Err(Error::Refused(format!(
            "already running in the background ({}): kachelctl stop",
            unit_description().unwrap_or_else(|| UNIT.into())
        )));
    }
    let server = &cfg.harness.server;
    if let Some(why) = crate::supervise::occupied(&server.host, server.port).await {
        return Err(Error::Refused(format!("port {}: {why}", server.port)));
    }
    // Catch config errors here instead of in the journal.
    if !args.router {
        let id = args.model.as_deref().unwrap_or(&cfg.harness.default_model);
        crate::launch::prepare(cfg, id, backend::Tool::Server, false, &args.sets)?;
    }
    if state == "failed" {
        // A failed unit of the same name blocks a new one.
        let _ = Command::new("systemctl")
            .args(["--user", "reset-failed", UNIT])
            .status();
    }

    let exe = std::env::current_exe().map_err(|source| Error::Io {
        context: "locating kachelctl".into(),
        source,
    })?;
    let mut serve = vec!["serve".to_owned()];
    if args.router {
        serve.push("--router".into());
    } else if let Some(model) = &args.model {
        serve.push(model.clone());
    }
    for set in &args.sets {
        serve.extend(["--set".into(), set.clone()]);
    }
    if !args.extra.is_empty() {
        serve.push("--".into());
        serve.extend(args.extra.iter().cloned());
    }
    let what = if args.router {
        "--router".to_owned()
    } else {
        args.model
            .clone()
            .unwrap_or_else(|| cfg.harness.default_model.clone())
    };
    let dir = cfg.dir.display().to_string();
    let mut cmd = Command::new("systemd-run");
    cmd.args(["--user", "--quiet", "--collect", &format!("--unit={UNIT}")])
        .arg(format!("--description=kachelctl serve {what}"))
        .args(["--property=Type=notify", "--property=KillMode=mixed"])
        // A crash later (e.g. CUDA out of memory when the desktop grew) restarts the server; at most 3 times in
        // 10 minutes, so a persistent failure does not loop.
        .args(["--property=Restart=on-failure", "--property=RestartSec=3"])
        .args([
            "--property=StartLimitIntervalSec=600",
            "--property=StartLimitBurst=3",
        ])
        .arg(format!(
            "--property=TimeoutStartSec={}",
            server.health_timeout_secs + 60
        ))
        .arg(format!(
            "--property=TimeoutStopSec={}",
            server.shutdown_grace_secs + 15
        ))
        .arg(format!("--working-directory={dir}"))
        .arg(format!("--setenv=KACHEL_CONFIG_DIR={dir}"))
        .arg(exe)
        .args(&serve);
    info!(
        "starting `kachelctl {}` in the background (unit {UNIT})",
        serve.join(" ")
    );
    let status = cmd.stdin(Stdio::null()).status().map_err(|source| Error::Io {
        context: "running systemd-run".into(),
        source,
    })?;
    if !status.success() {
        // No restarts after a failed first start: the cause (config, VRAM) needs a fix first.
        let _ = Command::new("systemctl").args(["--user", "stop", UNIT]).status();
        let _ = Command::new("systemctl")
            .args(["--user", "reset-failed", UNIT])
            .status();
        eprintln!("{}", crate::style::dim("--- last log lines (kachelctl logs) ---"));
        let _ = journal(&["-n", "25"]);
        return Err(Error::Refused(format!("background start of {what} failed")));
    }
    use crate::style;
    println!(
        "{}{} running in the background: {}  {}",
        style::pick("🚀 ", ""),
        style::name(&what),
        style::accent(format!("http://{}:{}", server.host, server.port)),
        style::dim("(kachelctl status | logs [-f] | stop)")
    );
    Ok(ExitCode::SUCCESS)
}

/// `kachelctl restart`: stop a running background server (if any), then start again. Without `--model`
/// it restarts what the unit runs (from its description), not the default model; with no unit running it
/// starts the default.
pub async fn restart(cfg: &Config, mut args: ServeArgs) -> Result<ExitCode> {
    if matches!(
        unit_state().as_str(),
        "active" | "activating" | "reloading" | "deactivating"
    ) {
        if args.model.is_none()
            && !args.router
            && let Some(desc) = unit_description()
            && let Some(id) = desc
                .trim_start_matches("kachelctl serve ")
                .split_whitespace()
                .next()
                .filter(|id| cfg.model_ids().any(|m| m == *id))
        {
            args.model = Some(id.to_owned());
        }
        let _ = stop()?;
    }
    start(cfg, args).await
}

pub fn stop() -> Result<ExitCode> {
    let state = unit_state();
    if !matches!(
        state.as_str(),
        "active" | "activating" | "reloading" | "deactivating"
    ) {
        if state == "failed" {
            let _ = Command::new("systemctl")
                .args(["--user", "reset-failed", UNIT])
                .status();
        }
        println!(
            "{}no background server running {}",
            crate::style::pick("💤 ", ""),
            crate::style::dim("(a foreground `kachelctl serve` stops with Ctrl+C)")
        );
        return Ok(ExitCode::SUCCESS);
    }
    let what = unit_description().unwrap_or_else(|| UNIT.into());
    let status = Command::new("systemctl")
        .args(["--user", "stop", UNIT])
        .status()
        .map_err(|source| Error::Io {
            context: "running systemctl".into(),
            source,
        })?;
    if !status.success() {
        return Err(Error::Refused(format!("systemctl --user stop {UNIT} failed")));
    }
    println!(
        "{}stopped: {}",
        crate::style::pick("🛑 ", ""),
        crate::style::name(&what)
    );
    Ok(ExitCode::SUCCESS)
}

pub fn logs(follow: bool, lines: u32) -> Result<ExitCode> {
    let n = lines.to_string();
    let mut args = vec!["-n", n.as_str()];
    if follow {
        args.push("-f");
    }
    journal(&args)
}

/// Streams `journalctl -o json` and renders each entry without the journal envelope
/// (hostname, identifier, pid — the terminal and the unit already say where we are):
/// `MM-DD HH:MM:SS.mmm <source> | <message>`. The source comes from `_COMM`: the supervisor
/// lets llama-server inherit the unit's stderr, so its lines are attributed to llama-server
/// itself and kachelctl's own lines to kachelctl. Timestamps matter (crashes are correlated
/// with what the desktop did to the VRAM), so they stay — local, with milliseconds. On a
/// terminal the source tag and the log level get ANSI colours (env_logger convention), so
/// streams can be told apart at a glance; piped output stays plain.
fn journal(extra: &[&str]) -> Result<ExitCode> {
    use std::io::{BufRead, Write};
    let color = crate::style::out();
    let mut child = Command::new("journalctl")
        .args(["--user", "-u", UNIT, "-o", "json", "--no-pager"])
        .args(extra)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|source| Error::Io {
            context: "running journalctl".into(),
            source,
        })?;
    let stdout = child.stdout.take().ok_or_else(|| Error::Io {
        context: "journalctl produced no output".into(),
        source: std::io::Error::other("no stdout pipe"),
    })?;
    let mut out = std::io::stdout().lock();
    for line in std::io::BufReader::new(stdout).lines() {
        let Ok(line) = line else { break };
        // Flush per line: `logs -f` is watched while agents work.
        if let Some(rendered) = render_journal_line(&line, color)
            && writeln!(out, "{rendered}").is_ok()
        {
            let _ = out.flush();
        }
    }
    let status = child.wait().map_err(|source| Error::Io {
        context: "running journalctl".into(),
        source,
    })?;
    Ok(if status.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// Renders one `journalctl -o json` entry; `None` for entries without a message or timestamp.
/// `color` adds ANSI styling (source tag + level); `false` renders the same text plainly.
fn render_journal_line(line: &str, color: bool) -> Option<String> {
    let entry: serde_json::Value = serde_json::from_str(line).ok()?;
    let message = entry.get("MESSAGE")?.as_str()?;
    let micros = entry
        .get("__REALTIME_TIMESTAMP")
        .and_then(serde_json::Value::as_str)
        .and_then(|s| s.parse::<i64>().ok())?;
    let comm = entry
        .get("_COMM")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let tag = paint(tag_style(comm), &format!("{comm:12}"), color);
    Some(format!(
        "{} {tag} | {}",
        local_timestamp(micros),
        color_level(strip_leading_timestamp(message), comm, color)
    ))
}

/// Applies a style only on a terminal; piped output gets the text verbatim.
fn paint(style: Style, text: &str, color: bool) -> String {
    if color {
        style.paint(text).to_string()
    } else {
        text.to_owned()
    }
}

/// Fixed colour per writer, so a glance separates llama-server from kachelctl from systemd.
fn tag_style(comm: &str) -> Style {
    match comm {
        "llama-server" => Color::Cyan.normal(),
        "kachelctl" => Color::Green.normal(),
        "systemd" => Style::new().dimmed(),
        _ => Style::new(),
    }
}

/// Level colours follow the env_logger/tracing-subscriber convention (ERROR red, WARN yellow,
/// INFO green, DEBUG blue, TRACE purple). Both level shapes are accepted: the full names
/// tracing writes and llama-server's single letters.
fn level_style(level: &str) -> Option<Style> {
    let style = match level {
        "ERROR" | "E" => Color::Red.normal().bold(),
        "WARN" | "W" => Color::Yellow.normal(),
        "INFO" | "I" => Color::Green.normal(),
        "DEBUG" | "D" => Color::Blue.normal(),
        "TRACE" | "T" => Color::Purple.normal(),
        _ => return None,
    };
    Some(style)
}

/// Colours the level token of a message in place. kachelctl lines carry a full level name
/// (`INFO admission: …`, after the stripped tracing timestamp); llama-server lines a single
/// letter after their build-relative time (`8.46.743.937 I slot …`). Everything else —
/// systemd lines, unrecognised shapes — is returned untouched.
fn color_level(message: &str, comm: &str, color: bool) -> String {
    match (comm, message.split_once(' ')) {
        ("kachelctl", Some((level, rest))) => match level_style(level) {
            Some(style) => format!("{} {}", paint(style, level, color), rest),
            None => message.to_owned(),
        },
        ("llama-server", Some((time, after))) if time.chars().all(|c| c.is_ascii_digit() || c == '.') => {
            match after.split_once(' ') {
                Some((level, rest)) if level.len() == 1 => match level_style(level) {
                    Some(style) => format!("{time} {} {rest}", paint(style, level, color)),
                    None => message.to_owned(),
                },
                _ => message.to_owned(),
            }
        }
        _ => message.to_owned(),
    }
}

/// Drops the RFC3339-style timestamp tracing puts in front of its lines
/// (`2026-12-17T21:55:21.001001Z  INFO ...`): the rendered local timestamp carries the same
/// information. llama-server lines start with a build-relative time (`8.46.743.937 I ...`)
/// and are left untouched; so is anything that is not a timestamp followed by whitespace.
fn strip_leading_timestamp(message: &str) -> &str {
    let b = message.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[13] != b':' || b[16] != b':' {
        return message;
    }
    let mut i = 19; // past "YYYY-MM-DDTHH:MM:SS"
    if b.get(i) == Some(&b'.') {
        i += 1;
        while b.get(i).is_some_and(|c| c.is_ascii_digit()) {
            i += 1;
        }
    }
    match b.get(i) {
        Some(b'Z') | Some(b'z') => i += 1,
        Some(b'+') | Some(b'-') => {
            i += 1;
            while b.get(i).is_some_and(|c| c.is_ascii_digit() || *c == b':') {
                i += 1;
            }
        }
        _ => {}
    }
    let after = i;
    while b.get(i).is_some_and(|c| *c == b' ') {
        i += 1;
    }
    // Only a timestamp actually followed by whitespace (a level) is stripped.
    if i > after && after >= 20 {
        &message[i..]
    } else {
        message
    }
}

/// `__REALTIME_TIMESTAMP` (µs since the epoch) -> local `MM-DD HH:MM:SS.mmm`.
fn local_timestamp(micros: i64) -> String {
    let secs = micros.div_euclid(1_000_000) as libc::time_t;
    let millis = micros.rem_euclid(1_000_000) / 1000;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: `secs` is a plain second count; `tm` is zeroed and owned by this call. A null
    // result (implausible timestamps) leaves `tm` zeroed: it renders as 01-01, honest enough.
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
        return "01-01 00:00:00.000".to_owned();
    }
    format!(
        "{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        millis
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(comm: &str, message: &str) -> String {
        format!(
            "{{\"MESSAGE\":{message:?},\"__REALTIME_TIMESTAMP\":\"1765998937538910\",\"_COMM\":{comm:?}}}"
        )
    }

    #[test]
    fn llama_lines_are_tagged_and_left_untouched() -> std::result::Result<(), Box<dyn std::error::Error>> {
        // llama-server's own timestamps are build-relative (seconds since server start) and
        // carry its own context; only the envelope is dropped.
        let rendered = render_journal_line(
            &entry(
                "llama-server",
                "8.46.743.937 I slot print_timing: id  1 | task 26689 | prompt eval time",
            ),
            false,
        )
        .ok_or("entry did not render")?;
        assert!(
            rendered.ends_with("| 8.46.743.937 I slot print_timing: id  1 | task 26689 | prompt eval time"),
            "wrong render: {rendered}"
        );
        assert!(
            rendered.contains("llama-server"),
            "missing source tag: {rendered}"
        );
        // The envelope is gone: no ISO date, no hostname, no pid.
        assert!(!rendered.contains("1765998937"), "envelope leaked: {rendered}");
        Ok(())
    }

    #[test]
    fn kachelctl_lines_lose_their_duplicate_timestamp() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        // tracing's RFC3339 prefix repeats the journal timestamp; the local one replaces it.
        let rendered = render_journal_line(
            &entry(
                "kachelctl",
                "2026-12-17T21:39:37.538910Z  INFO admission: seq 1 (chat) admitted: need 100, free 1000/262144",
            ),
            false,
        )
        .ok_or("entry did not render")?;
        assert!(
            rendered.contains("kachelctl    | INFO admission: seq 1 (chat) admitted"),
            "wrong render: {rendered}"
        );
        assert!(
            !rendered.contains("2026-12-17T21:39"),
            "timestamp leaked: {rendered}"
        );
        Ok(())
    }

    #[test]
    fn broken_entries_are_skipped_not_fatal() {
        assert!(render_journal_line("not json", false).is_none());
        assert!(render_journal_line("{\"MESSAGE\":\"x\"}", false).is_none()); // no timestamp
        assert!(render_journal_line("{\"__REALTIME_TIMESTAMP\":\"1\"}", false).is_none()); // no message
    }

    #[test]
    fn colours_follow_the_terminal() -> std::result::Result<(), Box<dyn std::error::Error>> {
        // env_logger convention: INFO green, WARN yellow, ERROR red; source tags get a fixed
        // hue (llama-server cyan, kachelctl green). Piped output (color = false) stays plain.
        let cases = [
            (
                entry("kachelctl", "2026-12-17T21:39:37Z  INFO admitted: seq 1"),
                "\x1b[32m",
            ),
            (
                entry("kachelctl", "2026-12-17T21:39:37Z  WARN hold expired"),
                "\x1b[33m",
            ),
            (
                entry("kachelctl", "2026-12-17T21:39:37Z  ERROR slot died"),
                "\x1b[1;31m",
            ),
            // The single-letter llama level is coloured too (W -> yellow), tag cyan.
            (
                entry("llama-server", "8.46.743.937 W slot full: recompute"),
                "\x1b[36m",
            ),
        ];
        for (line, code) in cases {
            let colored = render_journal_line(&line, true).ok_or("entry did not render")?;
            if !colored.contains(code) {
                return Err(format!("missing {code:?} in {colored:?}").into());
            }
            let plain = render_journal_line(&line, false).ok_or("entry did not render")?;
            if plain.contains('\u{1b}') {
                return Err(format!("escape leaked into plain output: {plain:?}").into());
            }
        }
        let llama = render_journal_line(
            &entry("llama-server", "8.46.743.937 W slot full: recompute"),
            true,
        )
        .ok_or("entry did not render")?;
        if !llama.contains("\x1b[33mW") {
            return Err(format!("llama level not coloured: {llama:?}").into());
        }
        Ok(())
    }

    #[test]
    fn only_real_timestamps_are_stripped() {
        // llama format: untouched.
        let llama = "8.46.743.937 I slot print_timing: x";
        assert_eq!(strip_leading_timestamp(llama), llama);
        // A date-like prefix not followed by whitespace (a level) is kept whole.
        let glued = "2026-12-17T21:39:37ZINFO whatever";
        assert_eq!(strip_leading_timestamp(glued), glued);
        // Offset and fraction variants strip correctly.
        assert_eq!(
            strip_leading_timestamp("2026-12-17T21:39:37.538910+01:00 INFO hello"),
            "INFO hello"
        );
        // Short and empty strings never panic.
        assert_eq!(strip_leading_timestamp(""), "");
        assert_eq!(strip_leading_timestamp("2026-12-17T21:3"), "2026-12-17T21:3");
    }

    #[test]
    fn local_timestamp_has_the_right_shape() -> std::result::Result<(), Box<dyn std::error::Error>> {
        // Zone-independent: only the rendered shape is checked (the host's local time is not
        // knowable portably without pulling in a time crate).
        let rendered = local_timestamp(1_765_998_937_538_910);
        let parts: Vec<&str> = rendered.split(' ').collect();
        let date_ok = parts[0].len() == 5 && parts[0].as_bytes()[2] == b'-';
        let time_ok = {
            let t = parts[1];
            t.len() == 12
                && t.as_bytes()[2] == b':'
                && t.as_bytes()[5] == b':'
                && t.as_bytes()[8] == b'.'
                && t.chars().all(|c| c.is_ascii_digit() || c == ':' || c == '.')
        };
        if !(parts.len() == 2 && date_ok && time_ok) {
            return Err(format!("bad timestamp shape: {rendered}").into());
        }
        Ok(())
    }
}
