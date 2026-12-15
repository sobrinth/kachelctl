//! `kachelctl serve`: render the llama-server command for a model and supervise it.

use std::process::ExitCode;
use std::time::Duration;

use backend::{LlamaCpp, ServerLaunch, Tool};
use config::{Config, FileState, Level};
use tracing::{info, warn};

use crate::supervise::{self, Supervision};
use crate::{Error, Result};

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    /// Model id from models.toml [default: default_model from harness.toml]
    model: Option<String>,
    /// Print the command and exit
    #[arg(long)]
    dry_run: bool,
    /// Extra llama-server args, appended as given (after `--`)
    #[arg(last = true, value_name = "LLAMA_ARGS")]
    extra: Vec<String>,
}

pub async fn serve(cfg: &Config, args: ServeArgs, json: bool) -> Result<ExitCode> {
    let id = args.model.as_deref().unwrap_or(&cfg.harness.default_model);
    let model = cfg.model(id)?;
    let server = &cfg.harness.server;
    let dry_run = args.dry_run;

    if !server.is_loopback() && server.api_key_file.is_none() {
        return Err(Error::Refused(format!(
            "host {} is reachable from outside: set server.api_key_file in harness.toml",
            server.host
        )));
    }
    // A missing file is fatal for a real start, but a dry run should still show the command.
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

    let (llama_args, issues) = cfg.launch_args(&model, family.as_deref());
    for issue in &issues {
        match issue.level {
            Level::Warning => warn!("[{}] {}", issue.id, issue.message),
            Level::Error => soft(format!("[{}] {}", issue.id, issue.message))?,
        }
    }

    let backend = LlamaCpp::new(cfg.build_location(&model.build)?.bin());
    let known = match backend.known_flags(Tool::Server) {
        Ok(known) => Some(known),
        Err(e) if dry_run => {
            warn!("{e}; flags not validated");
            None
        }
        Err(e) => return Err(e.into()),
    };
    let launch = ServerLaunch {
        model: &model.files[0],
        mmproj: model.mmproj.as_deref(),
        alias: id,
        host: &server.host,
        port: server.port,
        api_key_file: server.api_key_file.as_deref(),
    };
    let rendered = backend.render_server(&launch, &llama_args, known.as_ref(), &args.extra)?;
    for key in &rendered.dropped {
        warn!(
            "llama-server (build `{}`) does not know --{key}: left out (see `kachelctl check`)",
            model.build
        );
    }
    let line = crate::shell_line(&rendered.program, &rendered.argv);

    if dry_run {
        if json {
            let out = serde_json::json!({
                "model": id,
                "family": family,
                "build": model.build,
                "program": rendered.program,
                "argv": rendered.argv,
                "dropped": rendered.dropped,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        } else {
            println!("{line}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    info!(
        "model {id} (family {}, build {}): UI/API at http://{}:{}, model name `{id}`",
        family.as_deref().unwrap_or("?"),
        model.build,
        server.host,
        server.port
    );
    info!("+ {line}");
    supervise::run(Supervision {
        program: &rendered.program,
        argv: &rendered.argv,
        health_host: health_host(&server.host),
        port: server.port,
        health_timeout: Duration::from_secs(server.health_timeout_secs),
        grace: Duration::from_secs(server.shutdown_grace_secs),
        name: id,
    })
    .await
}

/// Where to reach the server from this machine.
fn health_host(host: &str) -> &str {
    match host {
        "0.0.0.0" => "127.0.0.1",
        "::" => "::1",
        other => other,
    }
}
