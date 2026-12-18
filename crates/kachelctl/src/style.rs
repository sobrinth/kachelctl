//! Terminal styling for human output: colours and emoji markers.
//!
//! Styling is decided once per stream (stdout, stderr) in `init`: on with a terminal, off when the
//! stream is piped, with `--json`, with `NO_COLOR` set, or with `TERM=dumb`; `--color always|never`
//! overrides. Every helper returns plain text when its stream is unstyled, so piped output (scripts,
//! grep, journald) is byte-for-byte what it was before styling existed.
//!
//! Emoji: only characters with `Emoji_Presentation` (East Asian Width W, always two columns) are used,
//! never text symbols turned into emoji by U+FE0F (`⚠️`, `ℹ️`): terminals and tmux disagree on their
//! width, which breaks alignment.

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};

use nu_ansi_term::{Color, Style};

static STDOUT: AtomicBool = AtomicBool::new(false);
static STDERR: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ColorChoice {
    /// Colours and emoji on a terminal, plain text when piped or with NO_COLOR
    #[default]
    Auto,
    Always,
    Never,
}

pub fn init(choice: ColorChoice, json: bool) {
    let env_allows = std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
        && std::env::var("TERM").map_or(true, |t| t != "dumb");
    let decide = |tty: bool| match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => tty && env_allows,
    };
    STDOUT.store(
        !json && decide(std::io::stdout().is_terminal()),
        Ordering::Relaxed,
    );
    STDERR.store(decide(std::io::stderr().is_terminal()), Ordering::Relaxed);
}

/// Is stdout styled?
pub fn out() -> bool {
    STDOUT.load(Ordering::Relaxed)
}

/// Is stderr styled?
pub fn err() -> bool {
    STDERR.load(Ordering::Relaxed)
}

/// `text` in `style` when stdout is styled, else verbatim.
pub fn paint(style: Style, text: impl AsRef<str>) -> String {
    paint_if(out(), style, text)
}

pub fn paint_if(on: bool, style: Style, text: impl AsRef<str>) -> String {
    let text = text.as_ref();
    if on && !text.is_empty() {
        style.paint(text).to_string()
    } else {
        text.to_owned()
    }
}

/// `fancy` when stdout is styled, else `plain`.
pub fn pick<'a>(fancy: &'a str, plain: &'a str) -> &'a str {
    if out() { fancy } else { plain }
}

pub fn dim(text: impl AsRef<str>) -> String {
    paint(Style::new().dimmed(), text)
}
pub fn bold(text: impl AsRef<str>) -> String {
    paint(Style::new().bold(), text)
}
pub fn good(text: impl AsRef<str>) -> String {
    paint(Color::Green.normal(), text)
}
pub fn warn(text: impl AsRef<str>) -> String {
    paint(Color::Yellow.normal(), text)
}
pub fn bad(text: impl AsRef<str>) -> String {
    paint(Color::Red.bold(), text)
}
pub fn accent(text: impl AsRef<str>) -> String {
    paint(Color::Cyan.normal(), text)
}
/// Model, build and file names.
pub fn name(text: impl AsRef<str>) -> String {
    paint(Color::Cyan.bold(), text)
}

/// Severity marker of a finding (`doctor`, `check`): emoji when styled, the old padded word when not.
pub fn level(level: &str) -> String {
    match (out(), level) {
        (true, "ok") => "✅".into(),
        (true, "warning") => "🟡".into(),
        (true, "error") => "❌".into(),
        (_, l) => format!("{l:7}"),
    }
}

/// `1 warning`, `2 warnings`, `0 errors`.
pub fn count(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// A signed percentage change, green when it is an improvement, red when a regression beyond `noise`
/// (a fraction, e.g. 0.02), dim in between. `higher_is_better` picks the direction.
pub fn delta(change: f64, noise: f64, higher_is_better: bool, text: impl AsRef<str>) -> String {
    let better = if higher_is_better { change } else { -change };
    if better > noise {
        good(text)
    } else if better < -noise {
        bad(text)
    } else {
        dim(text)
    }
}

/// A `width`-cell bar for a used/total ratio, green below 75%, yellow below 90%, red above;
/// empty when stdout is not styled.
pub fn bar(used: u64, total: u64, width: usize) -> String {
    if !out() || total == 0 {
        return String::new();
    }
    let ratio = (used as f64 / total as f64).clamp(0.0, 1.0);
    let eighths = (ratio * (width * 8) as f64).round() as usize;
    let (full, part) = (eighths / 8, eighths % 8);
    let mut s = "█".repeat(full);
    if full < width {
        s.push_str(["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"][part]);
        s.push_str(&" ".repeat(width - full - usize::from(part > 0)));
    }
    let color = if ratio < 0.75 {
        Color::Green
    } else if ratio < 0.9 {
        Color::Yellow
    } else {
        Color::Red
    };
    format!("{}{}{}", dim("▕"), color.paint(s), dim("▏"))
}

/// clap's help colours, matching the rest of the output.
pub fn clap_styles() -> clap::builder::Styles {
    use clap::builder::styling::{AnsiColor, Effects};
    clap::builder::Styles::styled()
        .header(AnsiColor::Green.on_default().effects(Effects::BOLD))
        .usage(AnsiColor::Green.on_default().effects(Effects::BOLD))
        .literal(AnsiColor::Cyan.on_default().effects(Effects::BOLD))
        .placeholder(AnsiColor::Cyan.on_default())
        .valid(AnsiColor::Green.on_default())
        .invalid(AnsiColor::Yellow.on_default())
        .error(AnsiColor::Red.on_default().effects(Effects::BOLD))
}

/// Log lines of interactive commands on a styled stderr: `HH:MM:SS ❌ message`, level marked by an
/// emoji (info gets a dim dot, so progress lines stay quiet). Unstyled stderr (journald, pipes) keeps
/// tracing's default format, which `kachelctl logs` parses.
pub struct Pretty;

impl<S, N> tracing_subscriber::fmt::FormatEvent<S, N> for Pretty
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    N: for<'a> tracing_subscriber::fmt::FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        ctx: &tracing_subscriber::fmt::FmtContext<'_, S, N>,
        mut writer: tracing_subscriber::fmt::format::Writer<'_>,
        event: &tracing::Event<'_>,
    ) -> std::fmt::Result {
        use tracing::Level;
        let mut message = String::new();
        ctx.field_format()
            .format_fields(tracing_subscriber::fmt::format::Writer::new(&mut message), event)?;
        let time = Style::new().dimmed().paint(clock());
        let (marker, styled) = match *event.metadata().level() {
            Level::ERROR => ("❌", Color::Red.bold().paint(message).to_string()),
            Level::WARN => ("🟡", Color::Yellow.normal().paint(message).to_string()),
            Level::INFO => (" ·", message),
            _ => (" ·", Style::new().dimmed().paint(message).to_string()),
        };
        writeln!(writer, "{time} {marker} {styled}")
    }
}

/// Local wall-clock time, `HH:MM:SS`.
fn clock() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: `now` is a plain second count; `tm` is zeroed and owned by this call.
    if unsafe { libc::localtime_r(&now, &mut tm) }.is_null() {
        return "--:--:--".into();
    }
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unstyled_output_is_verbatim() {
        // Default state (init not called): both streams unstyled.
        assert_eq!(paint(Color::Red.bold(), "x"), "x");
        assert_eq!(level("warning"), "warning");
        assert_eq!(level("ok"), "ok     ");
        assert_eq!(bar(1, 2, 10), "");
        assert_eq!(pick("🟢", "up"), "up");
        assert_eq!(count(1, "warning"), "1 warning");
        assert_eq!(count(0, "error"), "0 errors");
        assert_eq!(count(2, "build"), "2 builds");
    }
}
