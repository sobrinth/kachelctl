//! What `serve` and `run` share: resolve a model, check its files, layer its args, load the build's flags.

use backend::{KnownFlags, LlamaCpp, Rendered, Tool};
use config::{Config, FileState, Level, Model};
use toml::Table;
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
pub fn prepare(cfg: &Config, id: &str, tool: Tool, dry_run: bool) -> Result<Prepared> {
    let model = cfg.model(id)?;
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
    let (args, issues) = cfg.launch_args(&model, family.as_deref());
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
