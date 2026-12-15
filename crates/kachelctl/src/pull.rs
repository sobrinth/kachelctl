//! `kachelctl pull`: download a model's files into the flat store, verify them and pin them in the lock.
//!
//! Without `--update` the locked revision is used, and if every file of the model is already locked, no network
//! is needed at all (files present and verified are skipped, missing ones re-downloaded from the locked revision).
//! `--update` moves each source to the newest commit of its branch and replaces files whose content changed.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use config::{Config, LockedFile, Model};
use hub::{Hub, RemoteFile, glob_match};
use tracing::{info, warn};

use crate::verified::Verified;
use crate::{Error, Result};

#[derive(Debug, clap::Args)]
pub struct PullArgs {
    /// Model ids from models.toml [default: default_model]
    #[arg(add = crate::complete::models())]
    models: Vec<String>,
    /// All models in models.toml
    #[arg(long, conflicts_with = "models")]
    all: bool,
    /// Move to the newest commit of each source's branch, replacing changed files
    #[arg(long)]
    update: bool,
}

/// A file to have locally.
struct Target {
    /// Lock key: path below models_dir.
    key: String,
    repo: String,
    commit: String,
    file: RemoteFile,
    dest: PathBuf,
}

#[derive(Default)]
struct Tally {
    present: usize,
    downloaded: usize,
    changed: Vec<String>,
}

struct Session<'a> {
    cfg: &'a Config,
    hub: Hub,
    lock: config::Lock,
    verified: Verified,
    trees: HashMap<String, (String, Vec<RemoteFile>)>,
    update: bool,
    tally: Tally,
}

pub async fn pull(cfg: &Config, args: PullArgs) -> Result<ExitCode> {
    let ids: Vec<String> = if args.all {
        cfg.model_ids().map(str::to_owned).collect()
    } else if args.models.is_empty() {
        vec![cfg.harness.default_model.clone()]
    } else {
        args.models
    };
    let mut session = Session {
        cfg,
        hub: Hub::new(hub::find_token())?,
        lock: cfg.lock.clone(),
        verified: Verified::load(),
        trees: HashMap::new(),
        update: args.update,
        tally: Tally::default(),
    };
    let mut done: HashSet<PathBuf> = HashSet::new();
    for id in &ids {
        let model = cfg.model(id)?;
        let targets = session.targets(&model).await?;
        for target in targets {
            if done.insert(target.dest.clone()) {
                session.ensure(id, &target).await?;
            }
        }
    }
    let t = &session.tally;
    info!(
        "{} files present, {} downloaded{}",
        t.present,
        t.downloaded,
        if t.changed.is_empty() {
            String::new()
        } else {
            format!(", changed: {}", t.changed.join(", "))
        }
    );
    Ok(ExitCode::SUCCESS)
}

impl Session<'_> {
    /// The files `model` needs: everything matching `source.include`, plus its `files` and `mmproj`.
    async fn targets(&mut self, model: &Model) -> Result<Vec<Target>> {
        let id = &model.id;
        let source = model.source.as_ref().ok_or_else(|| {
            Error::Refused(format!(
                "model `{id}` has no source in models.toml: nothing to pull"
            ))
        })?;
        let repo = source.hf.as_str();
        let repo_dir = self.cfg.harness.models_dir.join(repo);
        let mut wanted = BTreeSet::new();
        for path in model.files.iter().chain(model.mmproj.iter()) {
            let rel = path.strip_prefix(&repo_dir).map_err(|_| {
                Error::Refused(format!(
                    "{id}: {} is not inside {}",
                    path.display(),
                    repo_dir.display()
                ))
            })?;
            wanted.insert(rel.to_string_lossy().into_owned());
        }
        let patterns: Vec<&str> = source
            .include
            .iter()
            .map(String::as_str)
            .chain(wanted.iter().map(String::as_str))
            .collect();
        let matches = |rel: &str| patterns.iter().any(|p| glob_match(p, rel));
        let key = |rel: &str| format!("{repo}/{rel}");

        let locked: Vec<(String, LockedFile)> = self
            .lock
            .files
            .iter()
            .filter(|(k, f)| f.repo == repo && k.strip_prefix(&format!("{repo}/")).is_some_and(matches))
            .map(|(k, f)| (k.clone(), f.clone()))
            .collect();
        let all_locked = wanted.iter().all(|w| self.lock.files.contains_key(&key(w)));

        if !self.update && all_locked {
            return Ok(locked
                .into_iter()
                .map(|(k, f)| Target {
                    dest: self.cfg.harness.models_dir.join(&k),
                    file: RemoteFile {
                        path: k.trim_start_matches(&format!("{repo}/")).to_owned(),
                        size: f.size,
                        sha256: Some(f.sha256),
                    },
                    key: k,
                    repo: f.repo,
                    commit: f.revision,
                })
                .collect());
        }

        // Without --update, stay on the revision already locked for this repo (consistent shards).
        let rev = match locked.first() {
            Some((_, f)) if !self.update => f.revision.clone(),
            _ => source.revision.clone().unwrap_or_else(|| "main".into()),
        };
        if !self.trees.contains_key(repo) {
            let commit = self.hub.revision(repo, &rev).await?;
            let tree = self.hub.tree(repo, &commit).await?;
            let short = &commit[..12.min(commit.len())];
            if rev == commit {
                info!("{repo}@{short}");
            } else {
                info!("{repo}: {rev} is {short}");
            }
            self.trees.insert(repo.to_owned(), (commit, tree));
        }
        let Some((commit, tree)) = self.trees.get(repo) else {
            return Ok(Vec::new());
        };
        for w in &wanted {
            if !tree.iter().any(|f| &f.path == w) {
                return Err(Error::Refused(format!(
                    "{id}: {w} does not exist in {repo} at {commit}"
                )));
            }
        }
        let targets: Vec<Target> = tree
            .iter()
            .filter(|f| matches(&f.path))
            .map(|f| Target {
                key: key(&f.path),
                repo: repo.to_owned(),
                commit: commit.clone(),
                file: f.clone(),
                dest: repo_dir.join(&f.path),
            })
            .collect();
        // Locked files of this model that the new revision no longer has.
        for (k, _) in &locked {
            if !targets.iter().any(|t| &t.key == k) {
                warn!("{k} is gone at {repo}@{commit}: removed from the lock (local file kept)");
                self.lock.files.remove(k);
            }
        }
        Ok(targets)
    }

    /// Makes `target` present and verified, and pins it.
    async fn ensure(&mut self, id: &str, t: &Target) -> Result<()> {
        let old = self.lock.files.get(&t.key).cloned();
        let gb = t.file.size as f64 / 1e9;
        let mut sha = None;
        if t.dest.is_file() {
            let size = std::fs::metadata(&t.dest).map(|m| m.len()).unwrap_or(0);
            if size == t.file.size {
                let actual = match self.verified.get(&t.dest) {
                    Some(sha) => sha.to_owned(),
                    None => {
                        info!("verifying {} ({gb:.1} GB)", t.key);
                        let sha = hub::sha256_file_async(t.dest.clone()).await?;
                        self.verified.insert(&t.dest, &sha);
                        self.verified.save();
                        sha
                    }
                };
                if t.file.sha256.as_ref().is_none_or(|expected| *expected == actual) {
                    sha = Some(actual);
                }
            }
            // A file that differs from the lock is damaged: fetch the locked one again. One that differs
            // from the remote without a lock entry may be the user's own version: only replace on --update.
            if sha.is_none() && old.is_none() && !self.update {
                return Err(Error::Refused(format!(
                    "{}: the local file differs from {}@{} (size or sha256). `kachelctl pull --update {id}` \
                     replaces it",
                    t.key,
                    t.repo,
                    &t.commit[..12.min(t.commit.len())]
                )));
            }
        }
        let sha = match sha {
            Some(sha) => {
                self.tally.present += 1;
                sha
            }
            None => {
                info!(
                    "downloading {} ({gb:.1} GB) from {}@{}",
                    t.key,
                    t.repo,
                    &t.commit[..12.min(t.commit.len())]
                );
                let sha = self.hub.download(&t.repo, &t.commit, &t.file, &t.dest).await?;
                self.verified.insert(&t.dest, &sha);
                self.verified.save();
                self.tally.downloaded += 1;
                sha
            }
        };

        let entry = LockedFile {
            repo: t.repo.clone(),
            revision: t.commit.clone(),
            size: t.file.size,
            sha256: sha,
            template_sha256: template_sha256(&t.dest).await,
        };
        match &old {
            Some(old) if old.sha256 != entry.sha256 => {
                let template = if old.template_sha256 != entry.template_sha256 {
                    " (chat template changed)"
                } else {
                    ""
                };
                info!("updated {}{template}", t.key);
                self.tally.changed.push(format!("{}{template}", t.key));
            }
            None => info!("pinned {}", t.key),
            _ => {}
        }
        if old.as_ref() != Some(&entry) {
            self.lock.files.insert(t.key.clone(), entry);
            self.lock.save(&self.cfg.lock_path())?;
        }
        Ok(())
    }
}

/// sha256 of a GGUF's `tokenizer.chat_template` (only the first shard of a split model has one).
async fn template_sha256(path: &Path) -> Option<String> {
    if path.extension().is_none_or(|e| e != "gguf") {
        return None;
    }
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || {
        let mut reader = gguf::Reader::open(&path).ok()?;
        match reader.find("tokenizer.chat_template").ok()?? {
            gguf::Value::String(template) => Some(hub::sha256_bytes(template.as_bytes())),
            _ => None,
        }
    })
    .await
    .ok()
    .flatten()
}
