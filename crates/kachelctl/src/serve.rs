//! `kachelctl serve`: render the llama-server command for a model and supervise it.

use std::process::ExitCode;
use std::time::Duration;

use backend::{ServerLaunch, Tool};
use config::Config;
use tracing::{info, warn};

use crate::supervise::{self, Supervision};
use crate::{Error, Result, launch};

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
    let server = &cfg.harness.server;
    if !server.is_loopback() && server.api_key_file.is_none() {
        return Err(Error::Refused(format!(
            "host {} is reachable from outside: set server.api_key_file in harness.toml",
            server.host
        )));
    }
    let p = launch::prepare(cfg, id, Tool::Server, args.dry_run)?;
    let launch = ServerLaunch {
        model: &p.model.files[0],
        mmproj: p.model.mmproj.as_deref(),
        alias: id,
        host: &server.host,
        port: server.port,
        api_key_file: server.api_key_file.as_deref(),
    };
    let rendered = p
        .backend
        .render_server(&launch, &p.args, p.known.as_ref(), &args.extra)?;
    for key in &rendered.dropped {
        warn!(
            "llama-server (build `{}`) does not know --{key}: left out (see `kachelctl check`)",
            p.model.build
        );
    }
    if args.dry_run {
        launch::print_dry_run(&p, &rendered, json)?;
        return Ok(ExitCode::SUCCESS);
    }

    info!(
        "model {id} (family {}, build {}): UI/API at http://{}:{}, model name `{id}`",
        p.family.as_deref().unwrap_or("?"),
        p.model.build,
        server.host,
        server.port
    );
    info!("+ {}", crate::shell_line(&rendered.program, &rendered.argv));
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
pub fn health_host(host: &str) -> &str {
    match host {
        "0.0.0.0" => "127.0.0.1",
        "::" => "::1",
        other => other,
    }
}
