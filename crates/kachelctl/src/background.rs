//! `kachelctl start` / `stop` / `logs`: `serve` in the background as a transient systemd user unit.
//!
//! No PID files or self-daemonizing (systemd-ready supervisor ADR): `start` runs the same `kachelctl serve`
//! under `systemd-run --user` with `Type=notify`, so it returns once the supervisor reports READY (model loaded,
//! `/health` OK) and fails with the log if the start fails. `stop` is `systemctl --user stop` (SIGTERM to the
//! supervisor, which shuts llama-server down), logs are in journald.

use std::process::{Command, ExitCode, Stdio};

use config::Config;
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
        eprintln!("--- last log lines (kachelctl logs) ---");
        let _ = journal(&["-n", "25"]);
        return Err(Error::Refused(format!("background start of {what} failed")));
    }
    println!(
        "{what} running in the background: http://{}:{}  (kachelctl status | logs [-f] | stop)",
        server.host, server.port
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
        println!("no background server running (a foreground `kachelctl serve` stops with Ctrl+C)");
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
    println!("stopped: {what}");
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

fn journal(extra: &[&str]) -> Result<ExitCode> {
    let status = Command::new("journalctl")
        // Timestamps matter: crashes are correlated with what the desktop did to the VRAM.
        .args(["--user", "-u", UNIT, "-o", "short-iso", "--no-pager"])
        .args(extra)
        .status()
        .map_err(|source| Error::Io {
            context: "running journalctl".into(),
            source,
        })?;
    Ok(if status.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
