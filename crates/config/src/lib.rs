//! Configuration of kachelctl: `harness.toml` (this machine) and `models.toml` (the model registry).
//!
//! Pure: reads files, never spawns anything. Resolution order for llama.cpp args, lowest first:
//! harness `args`, `[defaults.args]`, `[families.<arch>.args]`, the `inherits` chain, the model,
//! then the policies in [`Config::launch_args`] (context and GPU/CPU split).

mod harness;
mod lock;
mod registry;
mod resolve;

use std::fs;
use std::path::{Path, PathBuf};

pub use harness::{Build, Harness, LlamaCppSettings, Proxy, Router, Server};
pub use lock::{LOCK_FILE, Lock, LockedBuild, LockedFile, LockedPatch};
pub use registry::{Capabilities, Entry, Layer, Provenance, Registry, Source};
pub use resolve::{Issue, Level, Model, RESERVED_ARGS, reserved_keys};

pub const HARNESS_FILE: &str = "harness.toml";
pub const MODELS_FILE: &str = "models.toml";
/// Format of `harness.toml` and `models.toml` this kachelctl reads: their top-level `version`. A file
/// without one is taken as version 1 (`check` asks to add it).
pub const CONFIG_VERSION: u32 = 1;
/// Oldest config format this kachelctl still reads.
pub const MIN_CONFIG_VERSION: u32 = 1;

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
    #[error(
        "no {HARNESS_FILE} + {MODELS_FILE} in {start}, its parents or ~/.config/kachelctl \
         (use --config-dir, or start from the repo's examples/: \
         mkdir -p ~/.config/kachelctl && cp examples/*.toml ~/.config/kachelctl/)"
    )]
    NotFound { start: PathBuf },
    #[error(
        "{path}: config format version {found}, this kachelctl reads {MIN_CONFIG_VERSION} to {CONFIG_VERSION}{}",
        if *found > i64::from(CONFIG_VERSION) { ": the file is for a newer kachelctl, update kachelctl" } else { "" }
    )]
    UnsupportedVersion { path: PathBuf, found: i64 },
    #[error(
        "{path}: `version` must be a whole number (the config format, e.g. `version = {CONFIG_VERSION}`)"
    )]
    BadVersion { path: PathBuf },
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
    #[error("unknown build `{0}` (not in harness.toml [builds])")]
    NoSuchBuild(String),
    #[error("build `{0}` is not pinned in {LOCK_FILE} yet: run `kachelctl build`")]
    NotPinned(String),
    #[error("{path}: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "{path}: {source}\n(written by a newer kachelctl? reinstall: cargo install --path crates/kachelctl)"
    )]
    LockParse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("serializing {LOCK_FILE}: {0}")]
    Serialize(#[from] toml::ser::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone)]
pub struct Config {
    /// Directory holding the config files.
    pub dir: PathBuf,
    pub harness: Harness,
    pub registry: Registry,
    /// `kachel.lock` (empty if it does not exist yet).
    pub lock: Lock,
}

/// A model file compared with the lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileState {
    Missing,
    /// Present, not in the lock.
    Unpinned,
    /// Present, size differs from the lock (replaced or damaged).
    SizeMismatch {
        locked: u64,
        actual: u64,
    },
    Pinned,
}

/// Where the binaries of a build are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildLocation {
    /// `bin` set in harness.toml: used as is.
    Unmanaged { bin: PathBuf },
    /// Built by `kachelctl build` at the locked commit.
    Managed { dir: PathBuf, commit: String },
}

impl BuildLocation {
    pub fn bin(&self) -> PathBuf {
        match self {
            BuildLocation::Unmanaged { bin } => bin.clone(),
            BuildLocation::Managed { dir, .. } => dir.join("bin"),
        }
    }
}

impl Config {
    /// Loads `harness.toml` and `models.toml` from `dir`. Paths starting with `~/` are expanded.
    pub fn load(dir: &Path) -> Result<Self> {
        let mut harness: Harness = parse(&dir.join(HARNESS_FILE))?;
        let registry: Registry = parse(&dir.join(MODELS_FILE))?;
        harness.models_dir = expand_home(&harness.models_dir);
        harness.server.api_key_file = harness.server.api_key_file.as_deref().map(expand_home);
        for build in harness.builds.values_mut() {
            build.bin = build.bin.as_deref().map(expand_home);
        }
        let llama = &mut harness.llama_cpp;
        llama.src = expand_home(&llama.src);
        llama.builds_dir = expand_home(&llama.builds_dir);
        llama.cuda_home = expand_home(&llama.cuda_home);
        llama.host_compiler = llama.host_compiler.as_deref().map(expand_home);
        let lock = Lock::load(&dir.join(LOCK_FILE))?;
        Ok(Config {
            dir: dir.to_owned(),
            harness,
            registry,
            lock,
        })
    }

    /// Uses `explicit` if given, else the nearest directory from `start` upwards with both files,
    /// else [`user_config_dir`] (the live config, outside the repo).
    pub fn discover(explicit: Option<&Path>, start: &Path) -> Result<Self> {
        if let Some(dir) = explicit {
            return Config::load(dir);
        }
        let has_config = |dir: &Path| dir.join(HARNESS_FILE).is_file() && dir.join(MODELS_FILE).is_file();
        if let Some(dir) = start.ancestors().find(|dir| has_config(dir)) {
            return Config::load(dir);
        }
        match user_config_dir().filter(|dir| has_config(dir)) {
            Some(dir) => Config::load(&dir),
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

    /// Directory of a managed build at a commit: `<builds_dir>/<name>-<commit[..12]>`.
    pub fn managed_dir(&self, name: &str, commit: &str) -> PathBuf {
        let short = commit.get(..12).unwrap_or(commit);
        self.harness.llama_cpp.builds_dir.join(format!("{name}-{short}"))
    }

    /// Where the binaries of build `name` are: its `bin` override, or the managed dir of its locked commit.
    pub fn build_location(&self, name: &str) -> Result<BuildLocation> {
        let build = self
            .build(name)
            .ok_or_else(|| Error::NoSuchBuild(name.to_owned()))?;
        if let Some(bin) = &build.bin {
            return Ok(BuildLocation::Unmanaged { bin: bin.clone() });
        }
        let locked = self
            .lock
            .builds
            .get(name)
            .ok_or_else(|| Error::NotPinned(name.to_owned()))?;
        Ok(BuildLocation::Managed {
            dir: self.managed_dir(name, &locked.commit),
            commit: locked.commit.clone(),
        })
    }

    /// Lock key of a model file: its path below `models_dir`.
    pub fn lock_key(&self, path: &Path) -> Option<String> {
        path.strip_prefix(&self.harness.models_dir)
            .ok()
            .map(|rel| rel.to_string_lossy().into_owned())
    }

    /// The lock entry of a model file, if it is pinned.
    pub fn locked_file(&self, path: &Path) -> Option<&LockedFile> {
        self.lock.files.get(&self.lock_key(path)?)
    }

    /// Model file vs lock, cheap (size only; sha256 is checked by `pull`).
    pub fn file_state(&self, path: &Path) -> FileState {
        let Ok(meta) = std::fs::metadata(path) else {
            return FileState::Missing;
        };
        match self.locked_file(path) {
            None => FileState::Unpinned,
            Some(locked) if locked.size != meta.len() => FileState::SizeMismatch {
                locked: locked.size,
                actual: meta.len(),
            },
            Some(_) => FileState::Pinned,
        }
    }

    pub fn lock_path(&self) -> PathBuf {
        self.dir.join(LOCK_FILE)
    }
}

fn parse<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let text = fs::read_to_string(path).map_err(|source| Error::Read {
        path: path.to_owned(),
        source,
    })?;
    let parse_err = |source| Error::Parse {
        path: path.to_owned(),
        source,
    };
    // The format version first: a file for a newer kachelctl would otherwise fail on its first new key.
    let table: toml::Table = toml::from_str(&text).map_err(parse_err)?;
    check_version(path, table.get("version"))?;
    toml::from_str(&text).map_err(parse_err)
}

/// Accepts a missing `version` (= 1) or one in `MIN_CONFIG_VERSION..=CONFIG_VERSION`.
fn check_version(path: &Path, version: Option<&toml::Value>) -> Result<()> {
    let Some(version) = version else {
        return Ok(());
    };
    let found = version.as_integer().ok_or_else(|| Error::BadVersion {
        path: path.to_owned(),
    })?;
    if (i64::from(MIN_CONFIG_VERSION)..=i64::from(CONFIG_VERSION)).contains(&found) {
        Ok(())
    } else {
        Err(Error::UnsupportedVersion {
            path: path.to_owned(),
            found,
        })
    }
}

/// `$XDG_CONFIG_HOME/kachelctl`, else `~/.config/kachelctl`.
pub fn user_config_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))?;
    Some(base.join("kachelctl"))
}

/// Replaces a leading `~/` with `$HOME/`.
pub fn expand_home(path: &Path) -> PathBuf {
    match (path.strip_prefix("~"), std::env::var_os("HOME")) {
        (Ok(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => path.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_version_is_checked_before_the_rest() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let path = Path::new("harness.toml");
        assert!(check_version(path, None).is_ok());
        assert!(check_version(path, Some(&toml::Value::Integer(1))).is_ok());
        assert!(matches!(
            check_version(path, Some(&toml::Value::Integer(2))),
            Err(Error::UnsupportedVersion { found: 2, .. })
        ));
        assert!(matches!(
            check_version(path, Some(&toml::Value::String("1".into()))),
            Err(Error::BadVersion { .. })
        ));

        // A file from a newer kachelctl names its version, not its first unknown key.
        let dir = std::env::temp_dir().join(format!("kachel-config-version-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let file = dir.join(HARNESS_FILE);
        fs::write(
            &file,
            "version = 2\nmodels_dir = \"~/models\"\nsomething_new = true\n",
        )?;
        let err = parse::<harness::Harness>(&file)
            .err()
            .ok_or("a version 2 file parsed")?;
        assert!(err.to_string().contains("update kachelctl"), "{err}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
