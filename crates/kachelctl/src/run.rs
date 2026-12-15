//! `kachelctl run`: chat with a model in the terminal (llama-cli), with the same config as `serve`.

use std::os::unix::process::CommandExt;
use std::process::ExitCode;

use backend::{KnownFlags, Tool};
use config::Config;
use tracing::{debug, info, warn};

use crate::{Error, Result, launch};

#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// Model id from models.toml [default: default_model from harness.toml]
    #[arg(add = crate::complete::models())]
    model: Option<String>,
    /// Print the command and exit
    #[arg(long)]
    dry_run: bool,
    /// Override an arg for this start: KEY=VALUE on top of models.toml (KEY= removes it; ctx-size too)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    sets: Vec<String>,
    /// Extra llama-cli args, appended as given (after `--`)
    #[arg(last = true, value_name = "LLAMA_ARGS")]
    extra: Vec<String>,
}

pub fn run(cfg: &Config, args: RunArgs, json: bool) -> Result<ExitCode> {
    let id = args.model.as_deref().unwrap_or(&cfg.harness.default_model);
    let p = launch::prepare(cfg, id, Tool::Cli, args.dry_run, &args.sets)?;
    let rendered = p.backend.render_cli(
        &p.model.files[0],
        p.model.mmproj.as_deref(),
        &p.args,
        p.known.as_ref(),
        &args.extra,
    )?;

    // Server-only flags (metrics, cors-origins, ...) are expected to be dropped; others are worth a warning.
    let server_flags = p.backend.known_flags(Tool::Server).unwrap_or_default();
    for key in &rendered.dropped {
        if knows(&server_flags, key) {
            debug!("--{key} is server-only: left out for llama-cli");
        } else {
            warn!(
                "llama-cli (build `{}`) does not know --{key}: left out",
                p.model.build
            );
        }
    }
    if args.dry_run {
        launch::print_dry_run(&p, &rendered, json)?;
        return Ok(ExitCode::SUCCESS);
    }

    if let Ok(gpu) = crate::gpu::probe() {
        for proc in gpu.devices.iter().flat_map(|d| &d.processes) {
            if proc.name.starts_with("llama") {
                warn!(
                    "{} (pid {}) holds {} MiB of VRAM: {id} may not fit next to it",
                    proc.name,
                    proc.pid,
                    proc.used_mib.map(|m| m.to_string()).unwrap_or_else(|| "?".into())
                );
            }
        }
    }
    info!("+ {}", crate::shell_line(&rendered.program, &rendered.argv));
    // Replace this process: llama-cli owns the terminal, its exit code is ours.
    let err = std::process::Command::new(&rendered.program)
        .args(&rendered.argv)
        .exec();
    Err(Error::Io {
        context: format!("starting {}", rendered.program.display()),
        source: err,
    })
}

fn knows(flags: &KnownFlags, key: &str) -> bool {
    flags.contains(key) || flags.contains(&format!("no-{key}"))
}
