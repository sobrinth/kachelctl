//! `kachelctl check`: validate the config against the llama.cpp builds and the model store.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::ExitCode;

use backend::{KnownFlags, LlamaCpp, ServerLaunch, Tool};
use config::{BuildLocation, Config, FileState, Issue, Level};
use serde::Serialize;

use crate::Result;

#[derive(Debug, Serialize)]
struct Finding {
    level: Level,
    id: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    message: String,
}

#[derive(Default)]
struct Findings(Vec<Finding>);

impl Findings {
    fn push(&mut self, model: Option<&str>, issue: Issue) {
        self.0.push(Finding {
            level: issue.level,
            id: issue.id,
            model: model.map(str::to_owned),
            message: issue.message,
        });
    }

    fn error(&mut self, model: Option<&str>, id: &'static str, message: impl Into<String>) {
        self.push(model, Issue::error(id, message));
    }

    fn warning(&mut self, model: Option<&str>, id: &'static str, message: impl Into<String>) {
        self.push(model, Issue::warning(id, message));
    }
}

pub fn check(cfg: &Config, json: bool) -> Result<ExitCode> {
    let mut findings = Findings::default();
    let harness = &cfg.harness;

    for (file, version) in [
        (config::HARNESS_FILE, harness.version),
        (config::MODELS_FILE, cfg.registry.version),
    ] {
        if version.is_none() {
            findings.warning(
                None,
                "config.version-missing",
                format!(
                    "{file} has no `version`: add `version = {}` at the top (the config format it is written for)",
                    config::CONFIG_VERSION
                ),
            );
        }
    }
    if !cfg.registry.models.contains_key(&harness.default_model) {
        findings.error(
            None,
            "harness.default-model-unknown",
            format!("default_model `{}` is not in models.toml", harness.default_model),
        );
    }
    if !harness.server.is_exposure_allowed() {
        findings.error(
            None,
            "server.public-without-key",
            format!(
                "host {} is reachable from outside, set server.api_key_file \
                 (or server.allow_unauthenticated = true for a trusted LAN)",
                harness.server.host
            ),
        );
    } else if !harness.server.is_loopback() && harness.server.api_key_file.is_none() {
        findings.warning(
            None,
            "server.public-unauthenticated",
            format!(
                "host {} without API keys (allow_unauthenticated): restrict port {} with a firewall",
                harness.server.host, harness.server.port
            ),
        );
    }
    if let Some(file) = &harness.server.api_key_file {
        if !file.is_file() {
            findings.error(
                None,
                "server.api-key-file-missing",
                format!("{} does not exist", file.display()),
            );
        } else if let Ok(meta) = file.metadata() {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o077 != 0 {
                findings.warning(
                    None,
                    "server.api-key-file-perms",
                    format!(
                        "{} is readable beyond its owner (chmod 600 {})",
                        file.display(),
                        file.display()
                    ),
                );
            }
        }
    }

    let proxy = &harness.server.proxy;
    if proxy.enabled {
        if proxy.internal_port == 0 || proxy.internal_port == harness.server.port {
            findings.error(
                None,
                "server.proxy-port-conflict",
                format!(
                    "server.proxy.internal_port = {} must differ from server.port = {}",
                    proxy.internal_port, harness.server.port
                ),
            );
        }
        if proxy.hold_secs == 0 {
            findings.warning(
                None,
                "server.proxy-no-hold",
                "server.proxy.hold_secs = 0: requests that do not fit are rejected immediately (429) instead of waiting for KV space",
            );
        }
        if proxy.reserve_tokens == 0 || proxy.reserve_cap_tokens == 0 {
            findings.warning(
                None,
                "server.proxy-reserve",
                "server.proxy reserves 0 tokens: requests are admitted without generation headroom",
            );
        }
        if proxy.retry_after_secs == 0 {
            findings.warning(
                None,
                "server.proxy-retry-after",
                "server.proxy.retry_after_secs = 0: terminal 429s carry no Retry-After and clients may retry at once",
            );
        }
    }

    // Flags each build accepts.
    let mut flags: BTreeMap<&str, KnownFlags> = BTreeMap::new();
    for name in harness.builds.keys() {
        let location = match cfg.build_location(name) {
            Ok(location) => location,
            Err(e) => {
                findings.error(None, "build.not-pinned", e.to_string());
                continue;
            }
        };
        match &location {
            BuildLocation::Unmanaged { bin } => findings.warning(
                None,
                "build.unmanaged",
                format!("build `{name}` is not pinned (bin = {})", bin.display()),
            ),
            BuildLocation::Managed { dir, .. } if !dir.is_dir() => {
                findings.error(
                    None,
                    "build.not-built",
                    format!("build `{name}` is pinned but not built: run `kachelctl build --build {name}`"),
                );
                continue;
            }
            BuildLocation::Managed { .. } => {}
        }
        match LlamaCpp::new(location.bin()).known_flags(Tool::Server) {
            Ok(known) => {
                flags.insert(name, known);
            }
            Err(e) => findings.error(None, "build.unusable", format!("build `{name}`: {e}")),
        }
    }
    for name in cfg
        .lock
        .builds
        .keys()
        .filter(|n| !harness.builds.contains_key(*n))
    {
        findings.warning(
            None,
            "lock.stale-build",
            format!(
                "{} pins build `{name}`, which harness.toml does not define",
                config::LOCK_FILE
            ),
        );
    }

    // Shared layers run for every model, so they are validated against every build the models use:
    // a fork can know fewer flags than upstream ("stable" would hide that).
    let mut used_builds: BTreeSet<String> = BTreeSet::new();
    for (id, _) in &cfg.registry.models {
        if let Ok(model) = cfg.model(id) {
            used_builds.insert(model.build.clone());
        }
    }
    let checks: Vec<(String, &KnownFlags)> = if used_builds.is_empty() {
        let any = flags.get("stable").or_else(|| flags.values().next());
        any.map(|f| vec![("any".to_owned(), f)]).unwrap_or_default()
    } else {
        used_builds
            .iter()
            .filter_map(|name| flags.get(name.as_str()).map(|f| (name.clone(), f)))
            .collect()
    };
    for (build, known) in &checks {
        let tag = if checks.len() > 1 {
            format!(" (build `{build}`)")
        } else {
            String::new()
        };
        check_args(
            &mut findings,
            None,
            &format!("harness.toml args{tag}"),
            &harness.args,
            Some(known),
        );
        check_args(
            &mut findings,
            None,
            &format!("[defaults.args]{tag}"),
            &cfg.registry.defaults.args,
            Some(known),
        );
        for (family, layer) in &cfg.registry.families {
            check_args(
                &mut findings,
                None,
                &format!("[families.{family}.args]{tag}"),
                &layer.args,
                Some(known),
            );
        }
    }

    for (id, entry) in &cfg.registry.models {
        let model = match cfg.model(id) {
            Ok(model) => model,
            Err(e) => {
                findings.error(Some(id), "model.invalid", e.to_string());
                continue;
            }
        };
        let known = flags.get(model.build.as_str());
        // Only the entry's own args: inherited ones are reported at their parent.
        check_args(&mut findings, Some(id), "args", &entry.args, known);

        let missing: Vec<&Path> = model
            .local_files()
            .map(|p| p.as_path())
            .filter(|p| !p.is_file())
            .collect();
        for path in model.local_files() {
            match cfg.file_state(path) {
                FileState::Missing => findings.warning(
                    Some(id),
                    "model.file-missing",
                    format!("not downloaded: {} (kachelctl pull {id})", path.display()),
                ),
                FileState::Unpinned if model.source.is_some() => findings.warning(
                    Some(id),
                    "lock.file-unpinned",
                    format!(
                        "{} is not in {} (kachelctl pull {id})",
                        path.display(),
                        config::LOCK_FILE
                    ),
                ),
                FileState::SizeMismatch { locked, actual } => findings.error(
                    Some(id),
                    "lock.file-changed",
                    format!(
                        "{}: {actual} bytes, {} says {locked} (kachelctl pull {id} restores it)",
                        path.display(),
                        config::LOCK_FILE
                    ),
                ),
                FileState::Unpinned | FileState::Pinned => {}
            }
        }

        let family = match crate::family(&model) {
            Ok(family) => Some(family),
            Err(e) => {
                if missing.is_empty() {
                    findings.warning(
                        Some(id),
                        "model.family-unknown",
                        format!("family defaults not applied: {e}"),
                    );
                }
                None
            }
        };
        let (args, issues) = cfg.launch_args(&model, family.as_deref());
        for issue in issues {
            findings.push(Some(id), issue);
        }

        // Catches values that cannot be rendered (tables, nested arrays).
        let launch = ServerLaunch {
            model: &model.files[0],
            mmproj: model.mmproj.as_deref(),
            alias: id,
            host: &harness.server.host,
            port: harness.server.port,
            api_key_file: None,
            slot_save_path: None,
        };
        if let Err(e) = LlamaCpp::new("").render_server(&launch, &args, None, &[]) {
            findings.error(Some(id), "args.bad-value", e.to_string());
        }
    }

    let errors = findings.0.iter().filter(|f| f.level == Level::Error).count();
    let warnings = findings.0.len() - errors;
    if json {
        let out = serde_json::json!({
            "models": cfg.registry.models.len(),
            "errors": errors,
            "warnings": warnings,
            "findings": findings.0,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        use crate::style;
        for f in &findings.0 {
            let (level, message) = match f.level {
                Level::Error => ("error", style::bad(&f.message)),
                Level::Warning => ("warning", style::warn(&f.message)),
            };
            let model = f
                .model
                .as_deref()
                .map(|m| format!("{}: ", style::accent(m)))
                .unwrap_or_default();
            println!(
                "{} {} {model}{message}",
                style::level(level),
                style::dim(format!("[{}]", f.id))
            );
        }
        let text = format!(
            "{}, {} checked: {}, {}",
            crate::style::count(cfg.registry.models.len(), "model"),
            crate::style::count(flags.len(), "build"),
            crate::style::count(errors, "error"),
            crate::style::count(warnings, "warning"),
        );
        let dir = format!("({})", cfg.dir.display());
        if style::out() {
            let (marker, text) = if errors > 0 {
                ("💥", style::bad(text))
            } else if warnings > 0 {
                ("👀", style::warn(text))
            } else {
                ("🚀", style::good(text))
            };
            println!("{marker} {text} {}", style::dim(dir));
        } else {
            println!("{text} {dir}");
        }
    }
    Ok(if errors > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

fn check_args(
    findings: &mut Findings,
    model: Option<&str>,
    scope: &str,
    args: &toml::Table,
    known: Option<&KnownFlags>,
) {
    for key in config::reserved_keys(args) {
        findings.error(
            model,
            "args.reserved",
            format!("{scope}: `{key}` is set by kachelctl, remove it"),
        );
    }
    let Some(known) = known else { return };
    for (key, value) in args {
        if config::RESERVED_ARGS.contains(&key.as_str()) || known.accepts(key, value) {
            continue;
        }
        let flag = match value {
            toml::Value::Boolean(false) => format!("--no-{key}"),
            _ => format!("--{key}"),
        };
        findings.error(
            model,
            "args.unknown-flag",
            format!("{scope}: {flag} is not a llama-server flag in this build"),
        );
    }
}
