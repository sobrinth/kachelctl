//! Measurement history: `bench/<model>.jsonl` in the config repo, one JSON object per run, never rewritten.
//! Every record carries a `kind` (`speed`, `kld`, `prompts`) and the full context of the run ([`RunInfo`]).

use std::io::Write;
use std::path::PathBuf;

use config::{BuildLocation, Config, Model};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use toml::Table;

use crate::machine::Machine;
use crate::{Error, Result};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunInfo {
    pub date: String,
    pub model: String,
    /// `--set` overrides of this run, as given (empty = the model as configured).
    pub variant: Vec<String>,
    pub build: BuildRef,
    pub files: Vec<FileRef>,
    /// Resolved llama.cpp args (after layering and policies).
    pub args: Table,
    pub machine: Machine,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BuildRef {
    pub name: String,
    pub commit: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FileRef {
    pub path: String,
    pub sha256: Option<String>,
}

impl RunInfo {
    pub fn new(cfg: &Config, model: &Model, variant: &[String], args: &Table, machine: Machine) -> Self {
        let commit = match cfg.build_location(&model.build) {
            Ok(BuildLocation::Managed { commit, .. }) => commit,
            Ok(BuildLocation::Unmanaged { bin }) => backend::LlamaCpp::new(bin)
                .version()
                .ok()
                .and_then(|v| v.commit)
                .unwrap_or_default(),
            Err(_) => String::new(),
        };
        let files = model
            .files
            .iter()
            .chain(model.mmproj.iter())
            .map(|p| FileRef {
                path: cfg.lock_key(p).unwrap_or_else(|| p.display().to_string()),
                sha256: cfg.locked_file(p).map(|f| f.sha256.clone()),
            })
            .collect();
        RunInfo {
            date: crate::machine::now_utc(),
            model: model.id.clone(),
            variant: variant.to_vec(),
            build: BuildRef {
                name: model.build.clone(),
                commit,
            },
            files,
            args: args.clone(),
            machine,
        }
    }

    /// What differs from an earlier run, for explaining a delta.
    pub fn changes_since(&self, old: &RunInfo) -> Vec<String> {
        let mut out = Vec::new();
        if old.build.commit != self.build.commit {
            out.push(format!(
                "llama.cpp {} -> {}",
                short(&old.build.commit),
                short(&self.build.commit)
            ));
        }
        if old.files != self.files {
            out.push("model files changed".into());
        }
        for (key, value) in &self.args {
            match old.args.get(key) {
                Some(v) if v == value => {}
                Some(v) => out.push(format!("{key} {v} -> {value}")),
                None => out.push(format!("+{key} {value}")),
            }
        }
        for key in old.args.keys().filter(|k| !self.args.contains_key(*k)) {
            out.push(format!("-{key}"));
        }
        out.extend(crate::machine::diff(&old.machine, &self.machine));
        out
    }
}

pub fn short(commit: &str) -> &str {
    &commit[..commit.len().min(9)]
}

fn path(cfg: &Config, model: &str) -> PathBuf {
    cfg.dir.join("bench").join(format!("{model}.jsonl"))
}

pub fn append(cfg: &Config, model: &str, record: &impl Serialize) -> Result<PathBuf> {
    let path = path(cfg, model);
    let io = |source| Error::Io {
        context: format!("writing {}", path.display()),
        source,
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let line = serde_json::to_string(record)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(io)?;
    writeln!(file, "{line}").map_err(io)?;
    Ok(path)
}

/// Records of one kind, oldest first. Lines that do not parse (other kinds, older formats) are skipped.
pub fn read<T: DeserializeOwned>(cfg: &Config, model: &str, kind: &str) -> Vec<T> {
    let Ok(text) = std::fs::read_to_string(path(cfg, model)) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|v| v["kind"] == kind)
        .filter_map(|v| serde_json::from_value(v).ok())
        .collect()
}
