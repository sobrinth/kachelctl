//! `kachelctl build`: build llama.cpp at the locked commit (or move the pin) and record it in the lock.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use backend::LlamaCpp;
use backend::build::{self as llama_build, BUILD_INFO, BuildSpec, Git, Source};
use config::{Config, LlamaCppSettings, LockedBuild, LockedPatch};
use tracing::info;

use crate::release::{self, Archive};
use crate::{Error, Result};

#[derive(Debug, clap::Args)]
pub struct BuildArgs {
    /// Build name from harness.toml [builds]
    #[arg(long, default_value = "stable", add = crate::complete::builds())]
    build: String,
    /// Move the pin to the newest commit of llama_cpp.track (harness.toml), or to the newest release
    #[arg(long, conflicts_with_all = ["git_ref", "pr"])]
    update: bool,
    /// Move the pin to a tag, branch or commit (builds with `releases`: a release tag)
    #[arg(long = "ref", value_name = "REV", conflicts_with = "pr")]
    git_ref: Option<String>,
    /// Move the pin to the head of a llama.cpp pull request
    #[arg(long, value_name = "N")]
    pr: Option<u32>,
    /// Rebuild even if the build for this commit exists
    #[arg(long)]
    force: bool,
    /// Parallel compile jobs [default: all cores]
    #[arg(short, long)]
    jobs: Option<usize>,
}

pub fn build(cfg: &Config, args: BuildArgs) -> Result<ExitCode> {
    let name = args.build.as_str();
    let build = cfg
        .build(name)
        .ok_or_else(|| config::Error::NoSuchBuild(name.to_owned()))?;
    if let Some(bin) = &build.bin {
        return Err(Error::Refused(format!(
            "build `{name}` is unmanaged (bin = {}): remove `bin` from harness.toml to let kachelctl build it",
            bin.display()
        )));
    }
    let settings = &cfg.harness.llama_cpp;
    let pin = match &build.releases {
        Some(repo) => release_pin(cfg, repo, &args)?,
        None => git_pin(cfg, &args)?,
    };
    let commit = pin.commit().to_owned();

    let host = host_compiler(settings);
    let flags = llama_build::effective_cmake_flags(&build.cmake, host.as_deref());
    // Patches on top of the pinned commit (harness.toml `[builds.X] patches`): resolved against the
    // config dir, hashed for the lock, applied to the source at build time. An existing build is only
    // reused when it was made with the same patches.
    let mut patches = Vec::new();
    let mut patch_paths = Vec::new();
    for patch in &build.patches {
        let path = cfg.dir.join(patch);
        if !path.is_file() {
            return Err(Error::Refused(format!(
                "build `{name}`: patch {} does not exist (patches are relative to the config dir {})",
                path.display(),
                cfg.dir.display()
            )));
        }
        let sha256 = hub::sha256_file(&path)?;
        patch_paths.push(path);
        patches.push(LockedPatch {
            name: patch.display().to_string(),
            sha256,
        });
    }
    let out_dir = cfg.managed_dir(name, &commit);
    let existing = read_build_info(&out_dir)
        .filter(|info| info.commit == commit && info.cmake_flags == flags && info.patches == patches);

    let mut entry = match existing {
        Some(info) if !args.force => {
            info!("already built: {}", out_dir.display());
            info
        }
        _ => {
            let tools = llama_build::tool_versions(&settings.cuda_home, host.as_deref());
            let entry = LockedBuild {
                commit: commit.clone(),
                from: pin.from().to_owned(),
                archive: pin.archive().map(|a| a.url.clone()),
                archive_sha256: pin.archive().map(|a| a.sha256.clone()),
                patches: patches.clone(),
                cmake_flags: flags.clone(),
                nvcc: tools.nvcc,
                cuda: tools.cuda,
                cxx: tools.cxx,
                cmake: tools.cmake,
                driver: crate::gpu::probe().ok().map(|gpu| gpu.driver),
            };
            let info_text = toml::to_string_pretty(&entry).map_err(config::Error::from)?;
            let jobs = args
                .jobs
                .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
                .unwrap_or(4);
            let work_dir = settings.builds_dir.join(".work").join(name);
            info!("building `{name}` into {} ({jobs} jobs)", out_dir.display());
            let tarball = work_dir.join(format!("{commit}.tar.gz"));
            let source = match &pin {
                Pin::Git { git, commit, .. } => Source::Git { git, commit },
                Pin::Release(archive) => {
                    info!("source {}", archive.url);
                    crate::runtime()?.block_on(release::fetch(&archive.url, &archive.sha256, &tarball))?;
                    Source::Archive(&tarball)
                }
            };
            let started = Instant::now();
            llama_build::build(&BuildSpec {
                source,
                work_dir: &work_dir,
                out_dir: &out_dir,
                cmake_flags: &flags,
                patches: &patch_paths,
                cuda_home: &settings.cuda_home,
                jobs,
                info: &info_text,
            })?;
            info!("built in {:.0?}", started.elapsed());
            entry
        }
    };
    // The pin source may differ from the one recorded with an existing build (e.g. --ref to the same commit).
    entry.from = pin.from().to_owned();

    let version = LlamaCpp::new(out_dir.join("bin")).version()?;
    if !version.matches(&commit) {
        return Err(Error::Refused(format!(
            "{} reports commit {:?}, expected {commit}",
            out_dir.display(),
            version.commit
        )));
    }

    let mut lock = cfg.lock.clone();
    let changed = lock.builds.get(name) != Some(&entry);
    lock.builds.insert(name.to_owned(), entry);
    if changed {
        lock.save(&cfg.lock_path())?;
        info!(
            "pinned `{name}` at {} in {}",
            &commit[..12.min(commit.len())],
            cfg.lock_path().display()
        );
    } else {
        info!("`{name}` is up to date with {}", config::LOCK_FILE);
    }

    // Validate the config against the (new) build.
    let cfg = Config::load(&cfg.dir)?;
    crate::check::check(&cfg, false)
}

/// The source a build is pinned to.
enum Pin {
    Git { git: Git, commit: String, from: String },
    Release(Archive),
}

impl Pin {
    fn commit(&self) -> &str {
        match self {
            Pin::Git { commit, .. } => commit,
            Pin::Release(archive) => &archive.commit,
        }
    }

    fn from(&self) -> &str {
        match self {
            Pin::Git { from, .. } => from,
            Pin::Release(archive) => &archive.tag,
        }
    }

    fn archive(&self) -> Option<&Archive> {
        match self {
            Pin::Git { .. } => None,
            Pin::Release(archive) => Some(archive),
        }
    }
}

/// `--ref`/`--update`: ask GitHub. Otherwise the lock has everything (it never changes silently), and a build
/// without a lock entry starts at the newest release.
fn release_pin(cfg: &Config, repo: &str, args: &BuildArgs) -> Result<Pin> {
    if args.pr.is_some() {
        return Err(Error::Refused(format!(
            "build `{}` comes from the releases of {repo}: use --ref <release tag> or --update",
            args.build
        )));
    }
    let locked = cfg.lock.builds.get(&args.build).and_then(|locked| {
        Some(Archive {
            tag: locked.from.clone(),
            commit: locked.commit.clone(),
            url: locked.archive.clone()?,
            sha256: locked.archive_sha256.clone()?,
        })
    });
    let archive = match locked {
        Some(archive) if !args.update && args.git_ref.is_none() => archive,
        _ => crate::runtime()?.block_on(release::find(repo, args.git_ref.as_deref()))?,
    };
    info!("{repo} {} ({})", archive.tag, archive.commit);
    Ok(Pin::Release(archive))
}

fn git_pin(cfg: &Config, args: &BuildArgs) -> Result<Pin> {
    let name = args.build.as_str();
    let settings = &cfg.harness.llama_cpp;
    let git = Git::ensure_clone(&settings.src, &settings.remote)?;
    let locked = cfg.lock.builds.get(name);

    let (commit, from) = if args.update {
        git.fetch()?;
        (
            git.resolve(&format!("origin/{}", settings.track))?,
            settings.track.clone(),
        )
    } else if let Some(rev) = &args.git_ref {
        git.fetch()?;
        let commit = git
            .resolve(&format!("origin/{rev}"))
            .or_else(|_| git.resolve(rev))?;
        (commit, rev.clone())
    } else if let Some(pr) = args.pr {
        (git.fetch_pr(pr)?, format!("pr/{pr}"))
    } else if let Some(locked) = locked {
        // The locked commit may come from a newer lock than the local checkout knows.
        let commit = match git.resolve(&locked.commit) {
            Ok(commit) => commit,
            Err(_) => {
                git.fetch()?;
                git.resolve(&locked.commit)?
            }
        };
        (commit, locked.from.clone())
    } else {
        info!(
            "no {} entry for `{name}` yet: pinning the checkout's current commit",
            config::LOCK_FILE
        );
        (git.head()?, "checkout".to_owned())
    };
    info!("llama.cpp {}", git.describe(&commit)?);
    Ok(Pin::Git { git, commit, from })
}

/// The configured host compiler, else `$NVCC_CCBIN` (set by Arch's /etc/profile.d/cuda.sh).
pub fn host_compiler(settings: &LlamaCppSettings) -> Option<PathBuf> {
    settings.host_compiler.clone().or_else(|| {
        std::env::var_os("NVCC_CCBIN")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
}

fn read_build_info(out_dir: &std::path::Path) -> Option<LockedBuild> {
    let text = std::fs::read_to_string(out_dir.join(BUILD_INFO)).ok()?;
    toml::from_str(&text).ok()
}
