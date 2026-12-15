//! `harness.toml`: settings of this machine (paths, port, builds), not of any model.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Harness {
    /// Root of the flat model store (`<models_dir>/<org>/<repo>/<path>`).
    pub models_dir: PathBuf,
    /// Model started by `serve` without an argument.
    pub default_model: String,
    #[serde(default)]
    pub server: Server,
    /// Machine-wide llama.cpp args (e.g. `threads`), the lowest layer below `models.toml` defaults.
    #[serde(default)]
    pub args: toml::Table,
    /// llama.cpp builds by name. Models pick one with `build` (default `stable`).
    pub builds: BTreeMap<String, Build>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Server {
    pub host: String,
    pub port: u16,
    /// File with API keys, one per line (passed as `--api-key-file`). Required for a non-loopback host.
    pub api_key_file: Option<PathBuf>,
    /// MiB of VRAM `--fit` leaves free for the desktop.
    pub fit_target_mib: u32,
    /// How long a start may take until `/health` answers (a cold load of a big model takes minutes).
    pub health_timeout_secs: u64,
    /// After SIGTERM to llama-server, how long to wait before SIGKILL.
    pub shutdown_grace_secs: u64,
}

impl Default for Server {
    fn default() -> Self {
        Server {
            host: "127.0.0.1".into(),
            port: 8642,
            api_key_file: None,
            fit_target_mib: 1536,
            health_timeout_secs: 900,
            shutdown_grace_secs: 30,
        }
    }
}

impl Server {
    /// Whether the server only listens on the loopback interface.
    pub fn is_loopback(&self) -> bool {
        matches!(self.host.as_str(), "127.0.0.1" | "::1" | "localhost")
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Build {
    /// Directory with llama-server, llama-cli, ...
    pub bin: PathBuf,
}
