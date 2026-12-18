//! `kachelctl list`

use std::process::ExitCode;

use config::Config;
use serde::Serialize;

use crate::{Result, style};

#[derive(Debug, Serialize)]
struct Row {
    id: String,
    default: bool,
    downloaded: bool,
    inherits: Option<String>,
    context: Option<i64>,
    provenance: config::Provenance,
    description: Option<String>,
}

pub fn list(cfg: &Config, json: bool) -> Result<ExitCode> {
    let mut rows = Vec::new();
    for id in cfg.model_ids() {
        let entry = cfg.registry.models.get(id);
        let row = match cfg.model(id) {
            Ok(model) => {
                let downloaded = model.local_files().all(|f| f.is_file());
                Row {
                    downloaded,
                    id: id.to_owned(),
                    default: id == cfg.harness.default_model,
                    inherits: model.chain.get(1).cloned(),
                    context: model.capabilities.context,
                    provenance: model.provenance,
                    description: model.description,
                }
            }
            // Broken entries are listed; `check` explains them.
            Err(_) => Row {
                id: id.to_owned(),
                default: id == cfg.harness.default_model,
                downloaded: false,
                inherits: entry.and_then(|e| e.inherits.clone()),
                context: None,
                provenance: config::Provenance::default(),
                description: Some("(invalid entry, see `kachelctl check`)".into()),
            },
        };
        rows.push(row);
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(ExitCode::SUCCESS);
    }
    let width = rows.iter().map(|r| r.id.len()).max().unwrap_or(0);
    for r in &rows {
        let context = r
            .context
            .map(|c| format!("{}k", c / 1024))
            .unwrap_or_else(|| "-".into());
        let mut notes = Vec::new();
        if !r.downloaded {
            notes.push(style::warn("not downloaded"));
        }
        if r.provenance == config::Provenance::Community {
            notes.push(style::dim("community"));
        }
        let notes = if notes.is_empty() {
            String::new()
        } else {
            format!(
                "  {}{}{}",
                style::dim("["),
                notes.join(&style::dim(", ")),
                style::dim("]")
            )
        };
        let marker = match (r.default, style::out()) {
            (true, true) => "⭐",
            (false, true) => "  ",
            (true, false) => "*",
            (false, false) => " ",
        };
        let id = format!("{:width$}", r.id);
        println!(
            "{marker} {}  {}  {}{notes}",
            if r.default {
                style::name(id)
            } else {
                style::accent(id)
            },
            style::bold(format!("{context:>5}")),
            r.description.as_deref().unwrap_or(""),
        );
    }
    Ok(ExitCode::SUCCESS)
}
