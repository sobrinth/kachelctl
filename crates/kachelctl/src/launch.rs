//! What `serve` and `run` share: resolve a model, check its files, layer its args, load the build's flags.

use backend::{KnownFlags, LlamaCpp, Rendered, Tool};
use config::{Config, FileState, Level, Model};
use toml::{Table, Value};
use tracing::warn;

use crate::{Error, Result};

pub struct Prepared {
    pub model: Model,
    pub family: Option<String>,
    pub args: Table,
    pub backend: LlamaCpp,
    /// Flags of the target binary (`None` only in a dry run without a build).
    pub known: Option<KnownFlags>,
}

/// Problems that stop a real start only warn in a dry run, so it can still show the command.
pub fn prepare(cfg: &Config, id: &str, tool: Tool, dry_run: bool, sets: &[String]) -> Result<Prepared> {
    let mut model = cfg.model(id)?;
    let mut overrides = Vec::new();
    for set in sets {
        let (key, value) = parse_set(set)?;
        if key == "ctx-size" {
            model.capabilities.context = value.as_ref().and_then(Value::as_integer);
        } else {
            overrides.push((key, value));
        }
    }
    let soft = |message: String| -> Result<()> {
        if !dry_run {
            return Err(Error::Refused(message));
        }
        warn!("{message}");
        Ok(())
    };
    for path in model.files.iter().chain(model.mmproj.iter()) {
        match cfg.file_state(path) {
            FileState::Missing => soft(format!(
                "model file missing: {} (kachelctl pull {id})",
                path.display()
            ))?,
            FileState::SizeMismatch { locked, actual } => soft(format!(
                "{}: {actual} bytes, {} says {locked} (kachelctl pull {id} restores it)",
                path.display(),
                config::LOCK_FILE
            ))?,
            FileState::Unpinned => warn!("{} is not pinned (kachelctl pull {id})", path.display()),
            FileState::Pinned => {}
        }
    }
    let family = match crate::family(&model) {
        Ok(family) => Some(family),
        Err(e) => {
            soft(format!("cannot read the model family: {e}"))?;
            None
        }
    };
    let (args, issues) = cfg.launch_args_with(&model, family.as_deref(), &overrides);
    for issue in &issues {
        match issue.level {
            Level::Warning => warn!("[{}] {}", issue.id, issue.message),
            Level::Error => soft(format!("[{}] {}", issue.id, issue.message))?,
        }
    }
    let backend = LlamaCpp::new(cfg.build_location(&model.build)?.bin());
    let known = match backend.known_flags(tool) {
        Ok(known) => Some(known),
        Err(e) if dry_run => {
            warn!("{e}; flags not validated");
            None
        }
        Err(e) => return Err(e.into()),
    };
    Ok(Prepared {
        model,
        family,
        args,
        backend,
        known,
    })
}

/// `--set KEY=VALUE`: integers, floats and true/false are typed, anything else is a string; `KEY=` removes.
pub fn parse_set(set: &str) -> Result<(String, Option<Value>)> {
    let Some((key, value)) = set.split_once('=') else {
        return Err(Error::Refused(format!(
            "--set {set}: expected KEY=VALUE (KEY= removes the key)"
        )));
    };
    let key = key.trim_start_matches('-').to_owned();
    if key.is_empty() {
        return Err(Error::Refused(format!("--set {set}: empty key")));
    }
    if config::RESERVED_ARGS.contains(&key.trim()) {
        return Err(Error::Refused(format!(
            "--set {set}: kachelctl sets `{}` itself (harness.toml)",
            key.trim()
        )));
    }
    let value = if value.is_empty() {
        None
    } else if let Ok(i) = value.parse::<i64>() {
        Some(Value::Integer(i))
    } else if let Ok(f) = value.parse::<f64>() {
        Some(Value::Float(f))
    } else if let Ok(b) = value.parse::<bool>() {
        Some(Value::Boolean(b))
    } else {
        Some(Value::String(value.to_owned()))
    };
    Ok((key, value))
}

/// `--dry-run` output: the command line, or with `--json` the full rendering.
pub fn print_dry_run(p: &Prepared, rendered: &Rendered, json: bool) -> Result<()> {
    if json {
        let out = serde_json::json!({
            "model": p.model.id,
            "family": p.family,
            "build": p.model.build,
            "files": p.model.files,
            "program": rendered.program,
            "argv": rendered.argv,
            "args": p.args,
            "dropped": rendered.dropped,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("{}", crate::shell_line(&rendered.program, &rendered.argv));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets() -> std::result::Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            parse_set("n-cpu-moe=31")?,
            ("n-cpu-moe".into(), Some(Value::Integer(31)))
        );
        assert_eq!(parse_set("--temp=0.5")?, ("temp".into(), Some(Value::Float(0.5))));
        assert_eq!(
            parse_set("jinja=false")?,
            ("jinja".into(), Some(Value::Boolean(false)))
        );
        assert_eq!(
            parse_set("cache-type-k=q8_0")?,
            ("cache-type-k".into(), Some(Value::String("q8_0".into())))
        );
        assert_eq!(parse_set("n-cpu-moe=")?, ("n-cpu-moe".into(), None));
        assert!(parse_set("n-cpu-moe").is_err());
        Ok(())
    }
}
