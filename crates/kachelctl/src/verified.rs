//! Cache of verified file hashes (`~/.local/state/kachelctl/verified.toml`), so a 36 GB file is hashed once,
//! not on every `pull`. An entry is valid while size and mtime are unchanged. Local state, not reproducibility
//! data: losing it only costs a re-hash.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Deserialize, Serialize)]
pub struct Verified {
    #[serde(default)]
    files: BTreeMap<String, Entry>,
    #[serde(skip)]
    path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
struct Entry {
    size: u64,
    mtime_ns: u128,
    sha256: String,
}

pub fn state_dir() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("kachelctl")
}

impl Verified {
    /// Loads the cache; a missing or unreadable cache is empty.
    pub fn load() -> Self {
        let path = state_dir().join("verified.toml");
        let mut cache: Verified = std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| toml::from_str(&text).ok())
            .unwrap_or_default();
        cache.path = path;
        cache
    }

    /// The verified sha256 of `file`, if size and mtime still match.
    pub fn get(&self, file: &Path) -> Option<&str> {
        let (size, mtime_ns) = stamp(file)?;
        let entry = self.files.get(&file.to_string_lossy().into_owned())?;
        (entry.size == size && entry.mtime_ns == mtime_ns).then_some(entry.sha256.as_str())
    }

    pub fn insert(&mut self, file: &Path, sha256: &str) {
        if let Some((size, mtime_ns)) = stamp(file) {
            self.files.insert(
                file.to_string_lossy().into_owned(),
                Entry {
                    size,
                    mtime_ns,
                    sha256: sha256.to_owned(),
                },
            );
        }
    }

    /// Best effort: a failed write only means re-hashing next time.
    pub fn save(&self) {
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(text) = toml::to_string(self) {
            let _ = std::fs::write(&self.path, text);
        }
    }
}

fn stamp(file: &Path) -> Option<(u64, u128)> {
    let meta = std::fs::metadata(file).ok()?;
    let mtime = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    Some((meta.len(), mtime))
}
