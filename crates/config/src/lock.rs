//! `kachel.lock`: the pinned state (generated, committed). See the lock file ADR.
//!
//! Pins llama.cpp builds (`kachelctl build`) and model files (`kachelctl pull`).

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

pub const LOCK_FILE: &str = "kachel.lock";
const VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Lock {
    pub version: u32,
    #[serde(default)]
    pub builds: BTreeMap<String, LockedBuild>,
    /// Model files by path below `models_dir` (`<org>/<repo>/<path in repo>`).
    #[serde(default)]
    pub files: BTreeMap<String, LockedFile>,
}

/// One downloaded model file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LockedFile {
    /// Hugging Face repo (`org/name`).
    pub repo: String,
    /// Commit of the repo the file was taken from.
    pub revision: String,
    pub size: u64,
    pub sha256: String,
    /// sha256 of the GGUF's `tokenizer.chat_template`, if it has one (shows template changes in re-uploads).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_sha256: Option<String>,
}

impl Default for Lock {
    fn default() -> Self {
        Lock {
            version: VERSION,
            builds: BTreeMap::new(),
            files: BTreeMap::new(),
        }
    }
}

/// One llama.cpp build as it was made. Tool versions are `None` if the tool was not found.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LockedBuild {
    /// Full git commit.
    pub commit: String,
    /// What the commit was resolved from (`master`, a tag, `pr/123`, `checkout`).
    pub from: String,
    /// Source archive, for builds made from a release instead of the git checkout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_sha256: Option<String>,
    /// Patches applied to the source after checkout/extraction (harness.toml `[builds.X] patches`):
    /// the build then differs from the plain pinned commit, which the sha256 records.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patches: Vec<LockedPatch>,
    /// Effective cmake configure flags, including `CMAKE_CUDA_HOST_COMPILER`.
    pub cmake_flags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvcc: Option<String>,
    /// Version of the package providing the CUDA toolkit and runtime libraries (pacman, e.g. `13.5.1-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda: Option<String>,
    /// Version of the host compiler (the one in `CMAKE_CUDA_HOST_COMPILER`, else `g++`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cxx: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cmake: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
}

/// One entry of [`LockedBuild::patches`]: the patch as configured plus its content hash at build time.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LockedPatch {
    /// The path as listed in harness.toml, relative to the config dir (informational).
    pub name: String,
    /// sha256 of the patch file when the build was made.
    pub sha256: String,
}

impl Lock {
    /// Reads the lock; a missing file is an empty lock.
    pub fn load(path: &Path) -> Result<Self> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Lock::default()),
            Err(source) => {
                return Err(Error::Read {
                    path: path.to_owned(),
                    source,
                });
            }
        };
        let parse_err = |source| Error::LockParse {
            path: path.to_owned(),
            source,
        };
        // The version first: a lock from a newer kachelctl would otherwise fail on its first new key.
        let table: toml::Table = toml::from_str(&text).map_err(parse_err)?;
        let version = table.get("version").and_then(toml::Value::as_integer);
        if version != Some(i64::from(VERSION)) {
            let hint = match version {
                Some(v) if v > i64::from(VERSION) => "written by a newer kachelctl: update kachelctl",
                _ => "not a lock this kachelctl can read",
            };
            return Err(parse_err(serde::de::Error::custom(format!(
                "lock version {} (this kachelctl reads {VERSION}): {hint}",
                version.map_or_else(|| "missing".to_owned(), |v| v.to_string())
            ))));
        }
        let lock: Lock = toml::from_str(&text).map_err(parse_err)?;
        Ok(lock)
    }

    /// Writes the lock atomically (temp file + rename). A symlinked lock (e.g. into a dotfiles repo) stays a
    /// link: the rename happens next to the file it points to.
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = toml::to_string_pretty(self)?;
        let write_err = |source| Error::Write {
            path: path.to_owned(),
            source,
        };
        let target = match fs::canonicalize(path) {
            Ok(target) => target,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_owned(),
            Err(e) => return Err(write_err(e)),
        };
        let tmp = target.with_extension("lock.tmp");
        fs::write(&tmp, text).map_err(write_err)?;
        fs::rename(&tmp, &target).map_err(write_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("kachel-lock-test-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join(LOCK_FILE);
        assert_eq!(Lock::load(&path)?, Lock::default());

        let mut lock = Lock::default();
        lock.builds.insert(
            "stable".into(),
            LockedBuild {
                commit: "1c67757a4997c0942977c612328d8d9118549994".into(),
                from: "checkout".into(),
                archive: None,
                archive_sha256: None,
                cmake_flags: vec!["-DGGML_CUDA=ON".into()],
                nvcc: Some("13.5.79".into()),
                cuda: Some("13.5.1-1".into()),
                cxx: None,
                cmake: None,
                driver: None,
                patches: Vec::new(),
            },
        );
        lock.save(&path)?;
        let text = fs::read_to_string(&path)?;
        assert!(text.starts_with("version = 1"));
        assert_eq!(Lock::load(&path)?, lock);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn patches_roundtrip_and_old_locks_still_parse() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let with = toml::from_str::<LockedBuild>(
            r#"
            commit = "c"
            from = "master"
            cmake_flags = []

            [[patches]]
            name = "sleep.patch"
            sha256 = "abc"
            "#,
        )?;
        assert_eq!(
            with.patches,
            vec![LockedPatch {
                name: "sleep.patch".into(),
                sha256: "abc".into(),
            }]
        );
        // A lock written before patches existed parses as an unpatched build ...
        let without = toml::from_str::<LockedBuild>(
            r#"
            commit = "c"
            from = "master"
            cmake_flags = []
            "#,
        )?;
        assert!(without.patches.is_empty());
        // ... and an unpatched build serialises without the section.
        assert!(!toml::to_string(&without)?.contains("patches"));
        Ok(())
    }
}

#[cfg(test)]
mod location_tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{BuildLocation, Config, Harness, Registry};

    #[test]
    fn build_locations() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let harness: Harness = toml::from_str(
            r#"
            models_dir = "/models"
            default_model = "m"
            llama_cpp = { builds_dir = "/b" }
            [builds.stable]
            cmake = ["-DGGML_CUDA=ON"]
            [builds.mine]
            bin = "/opt/llama/bin"
            [builds.new]
            "#,
        )?;
        let registry: Registry = toml::from_str("[models.m]\nfiles = [\"m.gguf\"]")?;
        let mut lock = Lock::default();
        lock.builds.insert(
            "stable".into(),
            LockedBuild {
                commit: "1c67757a4997c0942977c612328d8d9118549994".into(),
                from: "master".into(),
                archive: None,
                archive_sha256: None,
                cmake_flags: vec![],
                nvcc: None,
                cuda: None,
                cxx: None,
                cmake: None,
                driver: None,
                patches: Vec::new(),
            },
        );
        let cfg = Config {
            dir: PathBuf::from("/cfg"),
            harness,
            registry,
            lock,
        };

        let stable = cfg.build_location("stable")?;
        assert_eq!(stable.bin(), PathBuf::from("/b/stable-1c67757a4997/bin"));
        assert!(matches!(stable, BuildLocation::Managed { .. }));
        assert_eq!(
            cfg.build_location("mine")?,
            BuildLocation::Unmanaged {
                bin: "/opt/llama/bin".into()
            }
        );
        assert!(matches!(cfg.build_location("new"), Err(Error::NotPinned(_))));
        assert!(matches!(cfg.build_location("nope"), Err(Error::NoSuchBuild(_))));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn save_keeps_a_symlinked_lock_a_link() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("kachel-lock-link-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("dotfiles"))?;
        let real = dir.join("dotfiles").join(LOCK_FILE);
        let link = dir.join(LOCK_FILE);
        Lock::default().save(&real)?;
        std::os::unix::fs::symlink(&real, &link)?;

        Lock::default().save(&link)?;
        assert!(
            fs::symlink_metadata(&link)?.file_type().is_symlink(),
            "the link was replaced"
        );
        assert!(Lock::load(&real).is_ok());
        assert!(!dir.join("kachel.lock.tmp").exists() && !dir.join("dotfiles/kachel.lock.tmp").exists());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
