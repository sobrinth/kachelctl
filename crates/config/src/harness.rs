//! `harness.toml`: settings of this machine (paths, port, builds), not of any model.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Harness {
    /// Config format version (`CONFIG_VERSION`); checked before parsing, `None` = 1.
    #[serde(default)]
    pub version: Option<u32>,
    /// Root of the flat model store (`<models_dir>/<org>/<repo>/<path>`).
    pub models_dir: PathBuf,
    /// Model started by `serve` without an argument.
    pub default_model: String,
    #[serde(default)]
    pub server: Server,
    /// `serve --router` settings.
    #[serde(default)]
    pub router: Router,
    /// Machine-wide llama.cpp args (e.g. `threads`), the lowest layer below `models.toml` defaults.
    #[serde(default)]
    pub args: toml::Table,
    /// Where llama.cpp is fetched and built.
    #[serde(default)]
    pub llama_cpp: LlamaCppSettings,
    /// llama.cpp builds by name. Models pick one with `build` (default `stable`).
    pub builds: BTreeMap<String, Build>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LlamaCppSettings {
    /// Shared git checkout. Builds use their own worktrees of it, so it is never moved.
    pub src: PathBuf,
    /// Cloned from here if `src` does not exist.
    pub remote: String,
    /// Managed builds go to `<builds_dir>/<name>-<commit>/bin`, work trees to `<builds_dir>/.work/<name>`.
    pub builds_dir: PathBuf,
    /// CUDA toolkit (nvcc in `<cuda_home>/bin`).
    pub cuda_home: PathBuf,
    /// Host compiler for nvcc (`CMAKE_CUDA_HOST_COMPILER`). Unset: `$NVCC_CCBIN`, else nvcc's default.
    pub host_compiler: Option<PathBuf>,
    /// Branch `build --update` follows.
    pub track: String,
}

impl Default for LlamaCppSettings {
    fn default() -> Self {
        LlamaCppSettings {
            src: "~/.local/src/llama.cpp".into(),
            remote: "https://github.com/ggml-org/llama.cpp".into(),
            builds_dir: "~/.local/share/kachelctl/builds".into(),
            cuda_home: "/opt/cuda".into(),
            host_compiler: None,
            track: "master".into(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Server {
    pub host: String,
    pub port: u16,
    /// File with API keys, one per line (passed as `--api-key-file`). Required for a non-loopback host
    /// unless `allow_unauthenticated` is set.
    pub api_key_file: Option<PathBuf>,
    /// Explicit opt-in to a non-loopback host without API keys (a trusted LAN behind a firewall).
    pub allow_unauthenticated: bool,
    /// MiB of VRAM `--fit` leaves free for the desktop.
    pub fit_target_mib: u32,
    /// How long a start may take until `/health` answers (a cold load of a big model takes minutes).
    pub health_timeout_secs: u64,
    /// After SIGTERM to llama-server, how long to wait before SIGKILL.
    pub shutdown_grace_secs: u64,
    /// `serve` enables slot save/restore (`kachelctl slot`) in ~/.local/state/kachelctl/slots.
    pub slots: bool,
    /// The KV admission coordinator in front of llama-server (see the ADR).
    #[serde(default)]
    pub proxy: Proxy,
}

impl Default for Server {
    fn default() -> Self {
        Server {
            host: "127.0.0.1".into(),
            port: 8642,
            api_key_file: None,
            allow_unauthenticated: false,
            fit_target_mib: 1536,
            health_timeout_secs: 900,
            shutdown_grace_secs: 30,
            slots: true,
            proxy: Proxy::default(),
        }
    }
}

/// `[server.proxy]`: the admission coordinator (ADR 2026_12_17_kv_admission_coordinator). It takes
/// `server.port`, moves llama-server to `internal_port`, and bounds the sum of concurrent KV usage so
/// parallel long requests cannot overflow the shared pool (the 500s that kill a slot).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Proxy {
    /// Run the coordinator on `server.port`; llama-server listens on `internal_port` instead.
    pub enabled: bool,
    /// Where llama-server listens when the proxy is enabled. Must differ from `server.port`.
    pub internal_port: u16,
    /// How long a request may wait for KV space before it gets a terminal 429 (clients time out
    /// long before this; keeps opencode's silent-hang bug #57049 away by staying small-ish).
    pub hold_secs: u64,
    /// Generation reserve for requests that do not bound `max_tokens` themselves.
    pub reserve_tokens: u32,
    /// Upper clamp for a client's `max_tokens` when used as the generation reserve.
    pub reserve_cap_tokens: u32,
    /// `Retry-After` of a terminal 429, in seconds. Kept small: opencode hangs on large values.
    pub retry_after_secs: u64,
}

impl Default for Proxy {
    fn default() -> Self {
        Proxy {
            enabled: false,
            internal_port: 8643,
            hold_secs: 120,
            reserve_tokens: 4096,
            reserve_cap_tokens: 65536,
            retry_after_secs: 10,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Router {
    /// Models loaded at the same time (llama-server `--models-max`, LRU unloading).
    pub models_max: u32,
    /// Also unload LRU models until a new one fits with this much VRAM free (`--models-memory-margin`).
    pub memory_margin_mib: Option<u32>,
    /// Models offered by the router. Unset: every model whose files are present.
    pub models: Option<Vec<String>>,
}

impl Default for Router {
    fn default() -> Self {
        Router {
            models_max: 1,
            memory_margin_mib: None,
            models: None,
        }
    }
}

impl Server {
    /// Whether the server only listens on the loopback interface.
    pub fn is_loopback(&self) -> bool {
        matches!(self.host.as_str(), "127.0.0.1" | "::1" | "localhost")
    }

    /// Whether `serve` may start: a loopback host, an API key, or the explicit opt-in.
    pub fn is_exposure_allowed(&self) -> bool {
        self.is_loopback() || self.api_key_file.is_some() || self.allow_unauthenticated
    }

    /// The host llama-server itself binds: loopback behind the coordinator (only the coordinator
    /// is exposed, so nothing bypasses admission), `host` otherwise.
    pub fn llama_host(&self) -> &str {
        if !self.proxy.enabled {
            &self.host
        } else if self.host.contains(':') {
            "::1"
        } else {
            "127.0.0.1"
        }
    }

    /// The port llama-server itself listens on: the coordinator's internal port when the proxy is
    /// enabled, `port` otherwise. Clients always use `port`.
    pub fn llama_port(&self) -> u16 {
        if self.proxy.enabled {
            self.proxy.internal_port
        } else {
            self.port
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Build {
    /// cmake configure flags of a managed build (recorded in the lock).
    #[serde(default)]
    pub cmake: Vec<String>,
    /// GitHub repo (`owner/name`) whose releases carry the source as an archive: a fork that does not publish its
    /// merged tree in git. Unset: the build comes from the llama.cpp checkout.
    pub releases: Option<String>,
    /// Unmanaged build: use the binaries in this directory as they are (not pinned, `build` refuses).
    pub bin: Option<PathBuf>,
    /// Patch files (relative to the config dir), applied to the source after checkout/extraction, in
    /// order. The build then differs from the plain pinned commit; the lock records each patch's
    /// sha256, so it stays reproducible. A patch that no longer applies fails the build (rebase it).
    #[serde(default)]
    pub patches: Vec<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server(host: &str, proxy: bool) -> Server {
        let mut s = Server {
            host: host.into(),
            ..Server::default()
        };
        s.proxy.enabled = proxy;
        s
    }

    #[test]
    fn llama_server_stays_on_loopback_behind_the_coordinator() {
        assert_eq!(server("0.0.0.0", true).llama_host(), "127.0.0.1");
        assert_eq!(server("192.168.0.10", true).llama_host(), "127.0.0.1");
        assert_eq!(server("::", true).llama_host(), "::1");
        assert_eq!(server("0.0.0.0", false).llama_host(), "0.0.0.0");
    }

    #[test]
    fn non_loopback_needs_a_key_or_the_opt_in() {
        assert!(server("127.0.0.1", true).is_exposure_allowed());
        let mut s = server("0.0.0.0", true);
        assert!(!s.is_exposure_allowed());
        s.allow_unauthenticated = true;
        assert!(s.is_exposure_allowed());
        s.allow_unauthenticated = false;
        s.api_key_file = Some("/k".into());
        assert!(s.is_exposure_allowed());
    }

    #[test]
    fn builds_list_their_patches() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let patches =
            |text: &str| -> std::result::Result<Vec<std::path::PathBuf>, Box<dyn std::error::Error>> {
                let h: Harness = toml::from_str(text)?;
                Ok(h.builds
                    .get("stable")
                    .map(|b| b.patches.clone())
                    .unwrap_or_default())
            };
        assert_eq!(
            patches(
                r#"
                models_dir = "/models"
                default_model = "m"
                llama_cpp = { builds_dir = "/b" }
                [builds.stable]
                patches = ["sleep.patch"]
                "#
            )?,
            vec![std::path::PathBuf::from("sleep.patch")]
        );
        // Unset: a plain build of the pinned commit.
        assert!(
            patches(
                r#"
            models_dir = "/models"
            default_model = "m"
            llama_cpp = { builds_dir = "/b" }
            [builds.stable]
            "#
            )?
            .is_empty()
        );
        Ok(())
    }
}
