//! Dynamic shell completion: model ids and build names come from the config at TAB time.
//!
//! Set up with `COMPLETE=fish kachelctl | source` (bash/zsh likewise). The config is found as usual:
//! `KACHEL_CONFIG_DIR`, the directory tree above the shell's cwd, then ~/.config/kachelctl.

use clap_complete::engine::{ArgValueCompleter, CompletionCandidate, PathCompleter, ValueCompleter};
use config::Config;

fn config() -> Option<Config> {
    let dir = std::env::var_os("KACHEL_CONFIG_DIR").map(std::path::PathBuf::from);
    let cwd = std::env::current_dir().ok()?;
    Config::discover(dir.as_deref(), &cwd).ok()
}

fn model_candidates(current: &std::ffi::OsStr) -> Vec<CompletionCandidate> {
    let Some(cfg) = config() else { return Vec::new() };
    let prefix = current.to_string_lossy();
    cfg.model_ids()
        .filter(|id| id.starts_with(prefix.as_ref()))
        .map(|id| {
            let help = cfg.model(id).ok().and_then(|m| m.description.clone());
            CompletionCandidate::new(id).help(help.map(Into::into))
        })
        .collect()
}

pub fn models() -> ArgValueCompleter {
    ArgValueCompleter::new(model_candidates)
}

/// `inspect` takes a model id or a .gguf path.
pub fn models_or_files() -> ArgValueCompleter {
    ArgValueCompleter::new(|current: &std::ffi::OsStr| {
        let mut out = model_candidates(current);
        out.extend(PathCompleter::any().complete(current));
        out
    })
}

pub fn builds() -> ArgValueCompleter {
    ArgValueCompleter::new(|current: &std::ffi::OsStr| {
        let Some(cfg) = config() else { return Vec::new() };
        let prefix = current.to_string_lossy();
        cfg.harness
            .builds
            .keys()
            .filter(|name| name.starts_with(prefix.as_ref()))
            .map(CompletionCandidate::new)
            .collect()
    })
}
