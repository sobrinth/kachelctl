//! Hugging Face Hub: pin revisions, list files with their sha256, download with resume, verify.
//!
//! Plain HTTPS against the public API: `/api/models/<repo>/revision/<rev>` (commit), `/api/models/<repo>/tree/
//! <commit>?recursive=true` (paths, sizes, LFS sha256, also for Xet-backed repos) and `/<repo>/resolve/<commit>/
//! <path>` (redirects to the CDN, supports ranges). Files go to an explicit destination (the flat model store),
//! not into the HF cache layout.

mod glob;

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

pub use glob::glob_match;

pub const ENDPOINT: &str = "https://huggingface.co";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{url}: {source}")]
    Http {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("{url}: HTTP {status}{hint}")]
    Status {
        url: String,
        status: u16,
        hint: &'static str,
    },
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}: sha256 {actual}, expected {expected}")]
    Checksum {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("{path}: {actual} bytes, expected {expected}")]
    Size {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
}

pub type Result<T> = std::result::Result<T, Error>;

/// A file in a repo at a commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
    /// Path inside the repo.
    pub path: String,
    pub size: u64,
    /// sha256 of the content (LFS/Xet files; `None` for small files stored in git).
    pub sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Hub {
    client: reqwest::Client,
    endpoint: String,
    token: Option<String>,
}

#[derive(Deserialize)]
struct RevisionInfo {
    sha: String,
}

#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<LfsInfo>,
}

#[derive(Deserialize)]
struct LfsInfo {
    oid: String,
}

impl Hub {
    /// `token` for gated/private repos (see [`find_token`]). It is only sent to the Hub itself: reqwest drops
    /// the Authorization header on the redirect to the CDN.
    pub fn new(token: Option<String>) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent(concat!("kachelctl/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(120))
            .build()
            .map_err(|source| Error::Http {
                url: ENDPOINT.into(),
                source,
            })?;
        Ok(Hub {
            client,
            endpoint: ENDPOINT.into(),
            token,
        })
    }

    /// The commit a revision (branch, tag, commit) points to.
    pub async fn revision(&self, repo: &str, rev: &str) -> Result<String> {
        let url = format!("{}/api/models/{repo}/revision/{rev}", self.endpoint);
        let info: RevisionInfo = self.get_json(&url).await?;
        Ok(info.sha)
    }

    /// All files of a repo at a commit.
    pub async fn tree(&self, repo: &str, commit: &str) -> Result<Vec<RemoteFile>> {
        let mut url = format!("{}/api/models/{repo}/tree/{commit}?recursive=true", self.endpoint);
        let mut files = Vec::new();
        loop {
            let response = self.send(&url, None).await?;
            let next = next_link(response.headers());
            let entries: Vec<TreeEntry> = response.json().await.map_err(|source| Error::Http {
                url: url.clone(),
                source,
            })?;
            files.extend(
                entries
                    .into_iter()
                    .filter(|e| e.kind == "file")
                    .map(|e| RemoteFile {
                        path: e.path,
                        size: e.size,
                        sha256: e.lfs.map(|lfs| lfs.oid),
                    }),
            );
            match next {
                Some(next) => url = next,
                None => break,
            }
        }
        Ok(files)
    }

    /// Downloads `file` to `dest` via `dest.part` (resumed if present), verifies size and sha256 and renames.
    /// Returns the sha256.
    pub async fn download(&self, repo: &str, commit: &str, file: &RemoteFile, dest: &Path) -> Result<String> {
        let url = format!("{}/{repo}/resolve/{commit}/{}", self.endpoint, file.path);
        let part = part_path(dest);
        if let Some(dir) = dest.parent() {
            tokio::fs::create_dir_all(dir)
                .await
                .map_err(io(format!("creating {}", dir.display())))?;
        }
        let mut have = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
        if have > file.size {
            have = 0;
        }
        if have < file.size {
            let range = (have > 0).then(|| format!("bytes={have}-"));
            let mut response = self.send(&url, range.as_deref()).await?;
            // 200 instead of 206: the server ignored the range, start over.
            let resumed = response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
            if !resumed {
                have = 0;
            }
            let mut out = tokio::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .append(resumed)
                .truncate(!resumed)
                .open(&part)
                .await
                .map_err(io(format!("opening {}", part.display())))?;
            let mut progress = Progress::new(&file.path, file.size, have);
            while let Some(chunk) = response.chunk().await.map_err(|source| Error::Http {
                url: url.clone(),
                source,
            })? {
                out.write_all(&chunk)
                    .await
                    .map_err(io(format!("writing {}", part.display())))?;
                have += chunk.len() as u64;
                progress.update(have);
            }
            out.flush()
                .await
                .map_err(io(format!("writing {}", part.display())))?;
            progress.finish(have);
        }
        if have != file.size {
            return Err(Error::Size {
                path: part,
                expected: file.size,
                actual: have,
            });
        }

        let actual = sha256_file_async(part.clone()).await?;
        if let Some(expected) = &file.sha256
            && *expected != actual
        {
            // A corrupt partial file would fail every resume: remove it.
            let _ = tokio::fs::remove_file(&part).await;
            return Err(Error::Checksum {
                path: dest.to_owned(),
                expected: expected.clone(),
                actual,
            });
        }
        tokio::fs::rename(&part, dest).await.map_err(io(format!(
            "moving {} to {}",
            part.display(),
            dest.display()
        )))?;
        Ok(actual)
    }

    async fn get_json<T: serde::de::DeserializeOwned>(&self, url: &str) -> Result<T> {
        let response = self.send(url, None).await?;
        response.json().await.map_err(|source| Error::Http {
            url: url.to_owned(),
            source,
        })
    }

    async fn send(&self, url: &str, range: Option<&str>) -> Result<reqwest::Response> {
        let mut request = self.client.get(url);
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        if let Some(range) = range {
            request = request.header(reqwest::header::RANGE, range);
        }
        let response = request.send().await.map_err(|source| Error::Http {
            url: url.to_owned(),
            source,
        })?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let hint = match status.as_u16() {
            401 | 403 => " (gated or private repo: set HF_TOKEN or run `hf auth login`)",
            404 => " (unknown repo, revision or file)",
            416 => " (range not satisfiable: delete the .part file)",
            _ => "",
        };
        Err(Error::Status {
            url: url.to_owned(),
            status: status.as_u16(),
            hint,
        })
    }
}

/// `HF_TOKEN`, else the token file of the `hf` CLI (`$HF_HOME/token`, default `~/.cache/huggingface/token`).
pub fn find_token() -> Option<String> {
    if let Some(token) = std::env::var("HF_TOKEN").ok().filter(|t| !t.trim().is_empty()) {
        return Some(token.trim().to_owned());
    }
    let home = std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/huggingface")))?;
    let token = std::fs::read_to_string(home.join("token")).ok()?;
    Some(token.trim().to_owned()).filter(|t| !t.is_empty())
}

/// `<dest>.part`
pub fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".part");
    dest.with_file_name(name)
}

/// sha256 of a file as lowercase hex (blocking; ~2 GB/s with SHA-NI).
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path).map_err(io(format!("opening {}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(io(format!("reading {}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

/// [`sha256_file`] on the blocking pool.
pub async fn sha256_file_async(path: PathBuf) -> Result<String> {
    let context = format!("hashing {}", path.display());
    tokio::task::spawn_blocking(move || sha256_file(&path))
        .await
        .map_err(|e| Error::Io {
            context,
            source: std::io::Error::other(e),
        })?
}

/// sha256 of bytes as lowercase hex.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `Link: <url>; rel="next"` (tree pagination).
fn next_link(headers: &reqwest::header::HeaderMap) -> Option<String> {
    let link = headers.get(reqwest::header::LINK)?.to_str().ok()?;
    link.split(',')
        .find(|part| part.contains("rel=\"next\""))
        .and_then(|part| {
            let start = part.find('<')? + 1;
            let end = part.find('>')?;
            part.get(start..end).map(str::to_owned)
        })
}

fn io(context: String) -> impl FnOnce(std::io::Error) -> Error {
    move |source| Error::Io { context, source }
}

/// Download progress on stderr: a live line on a terminal, else a line every 30 s (journald).
struct Progress<'a> {
    name: &'a str,
    total: u64,
    start_bytes: u64,
    started: Instant,
    last: Instant,
    tty: bool,
}

impl<'a> Progress<'a> {
    fn new(name: &'a str, total: u64, have: u64) -> Self {
        let now = Instant::now();
        Progress {
            name,
            total,
            start_bytes: have,
            started: now,
            last: now,
            tty: std::io::stderr().is_terminal(),
        }
    }

    fn update(&mut self, have: u64) {
        let every = if self.tty {
            Duration::from_millis(500)
        } else {
            Duration::from_secs(30)
        };
        if self.last.elapsed() >= every {
            self.last = Instant::now();
            self.print(have, false);
        }
    }

    fn finish(&mut self, have: u64) {
        self.print(have, true);
    }

    fn print(&self, have: u64, done: bool) {
        const MB: f64 = 1_000_000.0;
        let secs = self.started.elapsed().as_secs_f64().max(0.001);
        let rate = (have - self.start_bytes) as f64 / MB / secs;
        let pct = if self.total > 0 {
            have as f64 * 100.0 / self.total as f64
        } else {
            100.0
        };
        let eta = if rate > 0.0 {
            (self.total - have) as f64 / MB / rate
        } else {
            0.0
        };
        let line = format!(
            "{}: {:.1} / {:.1} GB ({pct:.0}%), {rate:.0} MB/s{}",
            self.name,
            have as f64 / 1e9,
            self.total as f64 / 1e9,
            if done {
                String::new()
            } else {
                format!(", {:.0} min left", eta / 60.0)
            }
        );
        let mut err = std::io::stderr();
        if self.tty {
            let _ = write!(err, "\r\x1b[2K{line}{}", if done { "\n" } else { "" });
        } else {
            let _ = writeln!(err, "{line}");
        }
        let _ = err.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_header() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::LINK,
            reqwest::header::HeaderValue::from_static(
                "<https://huggingface.co/api/models/x/tree/main?cursor=abc>; rel=\"next\"",
            ),
        );
        assert_eq!(
            next_link(&headers).as_deref(),
            Some("https://huggingface.co/api/models/x/tree/main?cursor=abc")
        );
        assert_eq!(next_link(&reqwest::header::HeaderMap::new()), None);
    }

    #[test]
    fn hashes() {
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(part_path(Path::new("/m/a.gguf")), PathBuf::from("/m/a.gguf.part"));
    }
}
