//! `kachelctl slot`: save the server's processed context (KV cache, recurrent state, checkpoints) to disk and
//! restore it later, also after a restart. A 13.6k-token context is ~640 MB and restores in <0.1 s instead of
//! ~5 s of prompt processing (bench 2026-12-15).
//!
//! `serve` passes `--slot-save-path` (this directory) unless `server.slots = false`. Next to each state file
//! kachelctl writes `<name>.toml` with the model it belongs to: restoring into another model is refused.

use std::path::PathBuf;
use std::process::ExitCode;

use config::Config;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::client::Client;
use crate::{Error, Result};

#[derive(Debug, clap::Subcommand)]
pub enum SlotCommand {
    /// Saved states
    List,
    /// Save the running server's context under NAME
    Save { name: String },
    /// Load NAME into the running server (same model file required)
    Restore {
        name: String,
        /// Restore even if the state was saved with another model file or build
        #[arg(long)]
        force: bool,
    },
    /// Delete a saved state
    Rm { name: String },
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Meta {
    model: String,
    model_path: String,
    build: String,
    tokens: u64,
    bytes: u64,
    saved: String,
}

pub fn dir() -> PathBuf {
    crate::verified::state_dir().join("slots")
}

pub async fn slot(cfg: &Config, command: SlotCommand, json_out: bool) -> Result<ExitCode> {
    match command {
        SlotCommand::List => list(json_out),
        SlotCommand::Save { name } => save(cfg, &name).await,
        SlotCommand::Restore { name, force } => restore(cfg, &name, force).await,
        SlotCommand::Rm { name } => {
            check_name(&name)?;
            for ext in ["bin", "toml"] {
                let path = dir().join(format!("{name}.{ext}"));
                if path.exists() {
                    std::fs::remove_file(&path).map_err(|source| Error::Io {
                        context: format!("removing {}", path.display()),
                        source,
                    })?;
                }
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn check_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if ok {
        Ok(())
    } else {
        Err(Error::Refused(format!(
            "slot name `{name}`: use letters, digits, . _ -"
        )))
    }
}

fn read_meta(name: &str) -> Option<Meta> {
    toml::from_str(&std::fs::read_to_string(dir().join(format!("{name}.toml"))).ok()?).ok()
}

/// What the running server serves, from `/props` (refuses router mode: slots belong to one model).
async fn server_model(client: &Client) -> Result<(String, String, String)> {
    let props = client.json("/props").await.ok_or_else(|| {
        Error::Refused(format!(
            "no server answering on {} (kachelctl serve)",
            client.base
        ))
    })?;
    if props["model_path"].as_str().is_none() {
        return Err(Error::Refused(
            "slots need a single-model server (not --router)".into(),
        ));
    }
    if props["is_sleeping"] == json!(true) {
        return Err(Error::Refused(
            "the server is sleeping (idle): send a request first".into(),
        ));
    }
    let s = |k: &str| props[k].as_str().unwrap_or_default().to_owned();
    Ok((s("model_alias"), s("model_path"), s("build_info")))
}

async fn action(client: &Client, action: &str, name: &str) -> Result<serde_json::Value> {
    let url = format!("{}/slots/0?action={action}", client.base);
    let response = client
        .post(&format!("/slots/0?action={action}"))
        .json(&json!({ "filename": format!("{name}.bin") }))
        .send()
        .await
        .map_err(|source| Error::Http {
            url: url.clone(),
            source,
        })?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        let hint = if status == reqwest::StatusCode::NOT_IMPLEMENTED || text.contains("slot_save_path") {
            " (server started without --slot-save-path: harness.toml server.slots, then restart serve)"
        } else {
            ""
        };
        return Err(Error::Refused(format!("{url}: HTTP {status}: {text}{hint}")));
    }
    Ok(serde_json::from_str(&text).unwrap_or_default())
}

async fn save(cfg: &Config, name: &str) -> Result<ExitCode> {
    check_name(name)?;
    let client = Client::new(cfg)?;
    let (model, model_path, build) = server_model(&client).await?;
    let r = action(&client, "save", name).await?;
    let meta = Meta {
        model,
        model_path,
        build,
        tokens: r["n_saved"].as_u64().unwrap_or(0),
        bytes: r["n_written"].as_u64().unwrap_or(0),
        saved: crate::machine::now_utc(),
    };
    let path = dir().join(format!("{name}.toml"));
    let text = toml::to_string(&meta).map_err(|e| Error::Refused(format!("slot metadata: {e}")))?;
    std::fs::write(&path, text).map_err(|source| Error::Io {
        context: format!("writing {}", path.display()),
        source,
    })?;
    println!(
        "{}saved {}: {} tokens of {}, {} MB in {:.0} ms",
        crate::style::pick("💾 ", ""),
        crate::style::name(name),
        meta.tokens,
        meta.model,
        meta.bytes / 1_000_000,
        r["timings"]["save_ms"].as_f64().unwrap_or(0.0)
    );
    Ok(ExitCode::SUCCESS)
}

async fn restore(cfg: &Config, name: &str, force: bool) -> Result<ExitCode> {
    check_name(name)?;
    let client = Client::new(cfg)?;
    let (model, model_path, build) = server_model(&client).await?;
    match read_meta(name) {
        Some(meta) if meta.model_path != model_path && !force => {
            return Err(Error::Refused(format!(
                "{name} was saved with {} ({}), the server runs {model} ({model_path}): --force to try anyway",
                meta.model, meta.model_path
            )));
        }
        Some(meta) if meta.build != build => {
            tracing::warn!(
                "{name} was saved on llama.cpp {}, the server is {build}",
                meta.build
            );
        }
        Some(_) => {}
        None if !dir().join(format!("{name}.bin")).exists() => {
            return Err(Error::Refused(format!(
                "no saved state `{name}` (kachelctl slot list)"
            )));
        }
        None => tracing::warn!("{name}: no metadata, cannot check the model"),
    }
    let r = action(&client, "restore", name).await?;
    println!(
        "{}restored {}: {} tokens in {:.0} ms; a request that starts with the same context continues from there",
        crate::style::pick("📂 ", ""),
        crate::style::name(name),
        r["n_restored"].as_u64().unwrap_or(0),
        r["timings"]["restore_ms"].as_f64().unwrap_or(0.0)
    );
    Ok(ExitCode::SUCCESS)
}

fn list(json_out: bool) -> Result<ExitCode> {
    let mut rows: Vec<(String, Meta)> = std::fs::read_dir(dir())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            (path.extension()? == "bin")
                .then(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()))?
        })
        .map(|name| {
            let meta = read_meta(&name).unwrap_or_default();
            (name, meta)
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    if json_out {
        let out: Vec<_> = rows
            .iter()
            .map(|(n, m)| json!({ "name": n, "meta": m }))
            .collect();
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(ExitCode::SUCCESS);
    }
    if rows.is_empty() {
        println!(
            "no saved states in {} (kachelctl slot save <name>)",
            dir().display()
        );
    }
    for (name, m) in rows {
        println!(
            "{} {:<14} {:>7} tokens {:>6} MB  {}",
            crate::style::name(format!("{name:<24}")),
            m.model,
            m.tokens,
            m.bytes / 1_000_000,
            m.saved.get(..16).unwrap_or(&m.saved).replace('T', " ")
        );
    }
    Ok(ExitCode::SUCCESS)
}
