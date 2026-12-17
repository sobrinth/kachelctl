//! Source archives of a llama.cpp fork that publishes its merged tree only as a GitHub release asset
//! (`[builds.<name>] releases = "owner/repo"`). The release tag itself does not point to that tree.

use std::path::Path;
use std::time::Duration;

use serde::Deserialize;

use crate::{Error, Result};

const API: &str = "https://api.github.com";
/// The asset that names the exact commit of its content: `llama.cpp-source-commit-<sha>.tar.gz`.
const ASSET_PREFIX: &str = "llama.cpp-source-commit-";
const ASSET_SUFFIX: &str = ".tar.gz";

/// A release's source archive, as pinned in the lock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Archive {
    pub tag: String,
    pub commit: String,
    pub url: String,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
struct Release {
    tag_name: String,
    assets: Vec<Asset>,
}

#[derive(Debug, Deserialize)]
struct Asset {
    name: String,
    digest: Option<String>,
    browser_download_url: String,
}

impl Release {
    fn archive(self) -> Option<Archive> {
        self.assets.into_iter().find_map(|asset| {
            let commit = asset
                .name
                .strip_prefix(ASSET_PREFIX)?
                .strip_suffix(ASSET_SUFFIX)?;
            let is_sha = commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit());
            let sha256 = asset.digest.as_deref()?.strip_prefix("sha256:")?;
            is_sha.then(|| Archive {
                tag: self.tag_name.clone(),
                commit: commit.to_owned(),
                url: asset.browser_download_url.clone(),
                sha256: sha256.to_owned(),
            })
        })
    }
}

/// The source archive of release `tag`, or of the newest release.
pub async fn find(repo: &str, tag: Option<&str>) -> Result<Archive> {
    let url = match tag {
        Some(tag) => format!("{API}/repos/{repo}/releases/tags/{tag}"),
        None => format!("{API}/repos/{repo}/releases/latest"),
    };
    let release: Release = get(&url).await?.json().await.map_err(http(&url))?;
    release.archive().ok_or_else(|| {
        Error::Refused(format!(
            "{url}: no {ASSET_PREFIX}<sha>{ASSET_SUFFIX} asset with a sha256 digest"
        ))
    })
}

/// Downloads `url` to `dest` unless it is already there, and verifies its sha256.
pub async fn fetch(url: &str, sha256: &str, dest: &Path) -> Result<()> {
    if dest.exists() && hub::sha256_file(dest)? == sha256 {
        return Ok(());
    }
    let bytes = get(url).await?.bytes().await.map_err(http(url))?;
    let actual = hub::sha256_bytes(&bytes);
    if actual != sha256 {
        return Err(Error::Refused(format!(
            "{url}: sha256 {actual}, expected {sha256}"
        )));
    }
    let io = |source| Error::Io {
        context: format!("writing {}", dest.display()),
        source,
    };
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    std::fs::write(dest, &bytes).map_err(io)
}

async fn get(url: &str) -> Result<reqwest::Response> {
    reqwest::Client::builder()
        .user_agent(concat!("kachelctl/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(120))
        .build()
        .map_err(http(url))?
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(http(url))
}

fn http(url: &str) -> impl FnOnce(reqwest::Error) -> Error {
    let url = url.to_owned();
    move |source| Error::Http { url, source }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_commit_archive() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let sha = "cf15641dff3f155f919c14c776ed38364e712c1c";
        let release = |digest: &str| {
            serde_json::from_str::<Release>(&format!(
                r#"{{"tag_name": "b1-mix", "assets": [
                    {{"name": "llama.cpp-source-b1-mix.tar.gz", "digest": "sha256:aa", "browser_download_url": "u1"}},
                    {{"name": "llama.cpp-source-commit-{sha}.tar.gz", "digest": {digest}, "browser_download_url": "u2"}}
                ]}}"#
            ))
        };
        let archive = release(r#""sha256:bb""#)?.archive();
        assert_eq!(
            archive,
            Some(Archive {
                tag: "b1-mix".into(),
                commit: sha.into(),
                url: "u2".into(),
                sha256: "bb".into(),
            })
        );
        // without a digest there is nothing to pin
        assert_eq!(release("null")?.archive(), None);
        Ok(())
    }
}
