//! `kachelctl serve`: render the llama-server command for a model and supervise it.

use std::process::ExitCode;
use std::time::Duration;

use backend::{LlamaCpp, PresetModel, RouterLaunch, ServerLaunch, Tool};
use config::{Config, FileState, RESERVED_ARGS};
use tracing::{info, warn};

use crate::supervise::{self, Supervision};
use crate::{Error, Result, launch};

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    /// Model id from models.toml [default: default_model from harness.toml]
    #[arg(add = crate::complete::models())]
    pub model: Option<String>,
    /// Router mode: offer all downloaded models (or harness.toml [router] models), loaded on request
    #[arg(long, conflicts_with = "model")]
    pub router: bool,
    /// Print the command and exit
    #[arg(long)]
    pub dry_run: bool,
    /// Override an arg for this start: KEY=VALUE on top of models.toml (KEY= removes it; ctx-size too)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    pub sets: Vec<String>,
    /// Extra llama-server args, appended as given (after `--`)
    #[arg(last = true, value_name = "LLAMA_ARGS")]
    pub extra: Vec<String>,
}

pub async fn serve(cfg: &Config, args: ServeArgs, json: bool) -> Result<ExitCode> {
    let id = args.model.as_deref().unwrap_or(&cfg.harness.default_model);
    let server = &cfg.harness.server;
    // With the proxy on, llama-server listens on the internal port and the coordinator takes
    // `server.port` (ADR 2026_12_17_kv_admission_coordinator).
    let llama_port = server.llama_port();
    if !server.is_exposure_allowed() {
        return Err(Error::Refused(format!(
            "host {} is reachable from outside: set server.api_key_file in harness.toml \
             (or server.allow_unauthenticated = true for a trusted LAN)",
            server.host
        )));
    }
    if !server.is_loopback() && server.api_key_file.is_none() {
        warn!(
            "host {} without API keys: anyone who can reach port {} can use the server",
            server.host, server.port
        );
    }
    // Extra args are appended after the rendered ones and would win: they must not override what
    // kachelctl sets itself (especially --host, which the loopback guard above depends on).
    for extra in &args.extra {
        let key = extra
            .trim_start_matches('-')
            .split('=')
            .next()
            .unwrap_or_default();
        if RESERVED_ARGS.contains(&key) {
            return Err(Error::Refused(format!(
                "extra arg `{extra}` sets `{key}`, which kachelctl sets itself (harness.toml, the model entry)"
            )));
        }
    }
    if args.router {
        return serve_router(cfg, &args, json).await;
    }
    let p = launch::prepare(cfg, id, Tool::Server, args.dry_run, &args.sets)?;
    let slots = server.slots.then(crate::slot::dir);
    if let Some(dir) = slots.as_deref().filter(|_| !args.dry_run) {
        std::fs::create_dir_all(dir).map_err(|source| Error::Io {
            context: format!("creating {}", dir.display()),
            source,
        })?;
    }
    let launch = ServerLaunch {
        model: &p.model.files[0],
        mmproj: p.model.mmproj.as_deref(),
        alias: id,
        host: server.llama_host(),
        port: llama_port,
        api_key_file: server.api_key_file.as_deref(),
        slot_save_path: slots.as_deref(),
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

    // The coordinator binds the client-facing port: check it before the (long) model load so a
    // conflict fails fast, and only for a real start (dry-run binds nothing).
    let mut proxy_handle = None;
    if server.proxy.enabled {
        if let Some(why) = supervise::occupied(&server.host, server.port).await {
            return Err(Error::Refused(format!("port {}: {why}", server.port)));
        }
        proxy_handle = Some(crate::proxy::spawn(server, id).await?);
    }

    // Accumulate what the server serves into the state dir, so `kachelctl stats` shows all-time
    // totals across restarts (a stop or crash loses at most one sampling interval; the file is
    // written atomically). Not in router mode: the router does not aggregate /metrics.
    let stats_task = match crate::client::Client::new(cfg) {
        Ok(client) => Some(crate::stats::spawn_sampler(client, crate::stats::path())),
        Err(e) => {
            warn!("stats sampling off ({e:#}): kachelctl stats shows stored totals only");
            None
        }
    };

    info!(
        "model {id} (family {}, build {}): UI/API at http://{}:{}, model name `{id}`",
        p.family.as_deref().unwrap_or("?"),
        p.model.build,
        server.host,
        server.port
    );
    info!("+ {}", crate::shell_line(&rendered.program, &rendered.argv));
    let code = supervise::run(Supervision {
        program: &rendered.program,
        argv: &rendered.argv,
        health_host: health_host(server.llama_host()),
        health_port: llama_port,
        port: server.port,
        health_timeout: Duration::from_secs(server.health_timeout_secs),
        grace: Duration::from_secs(server.shutdown_grace_secs),
        name: id,
    })
    .await?;
    if let Some(handle) = proxy_handle {
        handle.shutdown().await;
    }
    if let Some(task) = stats_task {
        task.abort();
    }
    Ok(code)
}

/// `serve --router`: all models in a generated preset INI, llama-server's router loads them on request.
async fn serve_router(cfg: &Config, args: &ServeArgs, json: bool) -> Result<ExitCode> {
    let server = &cfg.harness.server;
    let router = &cfg.harness.router;
    let default = &cfg.harness.default_model;
    if server.proxy.enabled {
        // The coordinator admits against one model's pool; the router swaps models (per-model pools).
        info!("proxy: admission is skipped in router mode (v1)");
    }
    let ids: Vec<String> = match &router.models {
        Some(ids) => ids.clone(),
        None => cfg.model_ids().map(str::to_owned).collect(),
    };
    // The router spawns its children with its own binary: every model must use the default model's build.
    let build = cfg.model(default)?.build;
    let mut prepared = Vec::new();
    for id in &ids {
        let model = cfg.model(id)?;
        if model.build != build {
            warn!(
                "{id}: uses build `{}`, the router runs `{build}`: left out",
                model.build
            );
            continue;
        }
        let missing = model
            .local_files()
            .any(|p| cfg.file_state(p) == FileState::Missing);
        if missing {
            warn!("{id}: not downloaded, left out (kachelctl pull {id})");
            continue;
        }
        prepared.push(launch::prepare(cfg, id, Tool::Server, args.dry_run, &args.sets)?);
    }
    let Some(first) = prepared.first() else {
        return Err(Error::Refused("no downloaded model to serve".into()));
    };
    let presets: Vec<PresetModel<'_>> = prepared
        .iter()
        .map(|p| PresetModel {
            id: &p.model.id,
            model: &p.model.files[0],
            mmproj: p.model.mmproj.as_deref(),
            args: &p.args,
            load_on_startup: &p.model.id == default,
        })
        .collect();
    let (ini, dropped) = LlamaCpp::render_preset(&presets, first.known.as_ref())?;
    for (id, key) in &dropped {
        warn!("{id}: llama-server (build `{build}`) does not know --{key}: left out of the preset");
    }
    let preset_path = crate::verified::state_dir().join("models.ini");
    let mut rendered = first.backend.render_router(&RouterLaunch {
        preset: &preset_path,
        host: &server.host,
        port: server.port,
        api_key_file: server.api_key_file.as_deref(),
        models_max: router.models_max,
        memory_margin_mib: router.memory_margin_mib,
    });
    rendered.argv.extend(args.extra.iter().cloned());
    let line = crate::shell_line(&rendered.program, &rendered.argv);
    let ids: Vec<&str> = presets.iter().map(|p| p.id).collect();

    if args.dry_run {
        if json {
            let out = serde_json::json!({
                "program": rendered.program,
                "argv": rendered.argv,
                "models": ids,
                "preset_path": preset_path,
                "preset": ini,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        } else {
            println!("{line}\n\n# {}\n{ini}", preset_path.display());
        }
        return Ok(ExitCode::SUCCESS);
    }

    write_atomic(&preset_path, &ini)?;
    info!(
        "router with {} models ({}), {} loaded at a time, `{default}` at startup: http://{}:{}",
        ids.len(),
        ids.join(", "),
        router.models_max,
        server.host,
        server.port
    );
    info!("preset {}", preset_path.display());
    info!("+ {line}");
    supervise::run(Supervision {
        program: &rendered.program,
        argv: &rendered.argv,
        health_host: health_host(&server.host),
        // Router mode never spawns the coordinator (v1): llama-server binds `server.port` itself.
        health_port: server.port,
        port: server.port,
        health_timeout: Duration::from_secs(server.health_timeout_secs),
        grace: Duration::from_secs(server.shutdown_grace_secs),
        name: "router",
    })
    .await
}

fn write_atomic(path: &std::path::Path, text: &str) -> Result<()> {
    let io = |source| Error::Io {
        context: format!("writing {}", path.display()),
        source,
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let tmp = path.with_extension("ini.tmp");
    std::fs::write(&tmp, text).map_err(io)?;
    std::fs::rename(&tmp, path).map_err(io)
}

/// Where to reach the server from this machine.
pub fn health_host(host: &str) -> &str {
    match host {
        "0.0.0.0" => "127.0.0.1",
        "::" => "::1",
        other => other,
    }
}
