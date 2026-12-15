//! Configuration of kachelctl: `harness.toml` (this machine) and `models.toml` (the model registry).
//!
//! Pure: reads files, never spawns anything. Resolution order for llama.cpp args, lowest first:
//! harness `args`, `[defaults.args]`, `[families.<arch>.args]`, the `inherits` chain, the model,
//! then the policies in [`Config::launch_args`] (context and GPU/CPU split).

mod harness;
mod registry;
mod resolve;

use std::fs;
use std::path::{Path, PathBuf};

pub use harness::{Build, Harness, Server};
pub use registry::{Capabilities, Entry, Layer, Provenance, Registry, Source};
pub use resolve::{Issue, Level, Model, RESERVED_ARGS, reserved_keys};

pub const HARNESS_FILE: &str = "harness.toml";
pub const MODELS_FILE: &str = "models.toml";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("no {HARNESS_FILE} + {MODELS_FILE} in {start} or any parent (use --config-dir)")]
    NotFound { start: PathBuf },
    #[error("unknown model `{id}` (known: {})", known.join(", "))]
    UnknownModel { id: String, known: Vec<String> },
    #[error("model `{model}` inherits from unknown model `{parent}`")]
    UnknownParent { model: String, parent: String },
    #[error("inheritance cycle: {}", chain.join(" -> "))]
    Cycle { chain: Vec<String> },
    #[error("model `{model}` has no files")]
    NoFiles { model: String },
    #[error("model `{model}` uses unknown build `{build}`")]
    UnknownBuild { model: String, build: String },
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone)]
pub struct Config {
    /// Directory holding the config files.
    pub dir: PathBuf,
    pub harness: Harness,
    pub registry: Registry,
}

impl Config {
    /// Loads `harness.toml` and `models.toml` from `dir`. Paths starting with `~/` are expanded.
    pub fn load(dir: &Path) -> Result<Self> {
        let mut harness: Harness = parse(&dir.join(HARNESS_FILE))?;
        let registry: Registry = parse(&dir.join(MODELS_FILE))?;
        harness.models_dir = expand_home(&harness.models_dir);
        harness.server.api_key_file = harness.server.api_key_file.as_deref().map(expand_home);
        for build in harness.builds.values_mut() {
            build.bin = expand_home(&build.bin);
        }
        Ok(Config {
            dir: dir.to_owned(),
            harness,
            registry,
        })
    }

    /// Uses `explicit` if given, else the nearest directory from `start` upwards with both files.
    pub fn discover(explicit: Option<&Path>, start: &Path) -> Result<Self> {
        if let Some(dir) = explicit {
            return Config::load(dir);
        }
        let found = start
            .ancestors()
            .find(|dir| dir.join(HARNESS_FILE).is_file() && dir.join(MODELS_FILE).is_file());
        match found {
            Some(dir) => Config::load(dir),
            None => Err(Error::NotFound {
                start: start.to_owned(),
            }),
        }
    }

    pub fn model_ids(&self) -> impl Iterator<Item = &str> {
        self.registry.models.keys().map(String::as_str)
    }

    pub fn build(&self, name: &str) -> Option<&Build> {
        self.harness.builds.get(name)
    }
}

fn parse<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let text = fs::read_to_string(path).map_err(|source| Error::Read {
        path: path.to_owned(),
        source,
    })?;
    toml::from_str(&text).map_err(|source| Error::Parse {
        path: path.to_owned(),
        source,
    })
}

/// Replaces a leading `~/` with `$HOME/`.
pub fn expand_home(path: &Path) -> PathBuf {
    match (path.strip_prefix("~"), std::env::var_os("HOME")) {
        (Ok(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => path.to_owned(),
    }
}
