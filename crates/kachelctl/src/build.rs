//! `kachelctl build`: build llama.cpp at the locked commit (or move the pin) and record it in the lock.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use backend::LlamaCpp;
use backend::build::{self as llama_build, BUILD_INFO, BuildSpec, Git};
use config::{Config, LlamaCppSettings, LockedBuild};
use tracing::info;

use crate::{Error, Result};

#[derive(Debug, clap::Args)]
pub struct BuildArgs {
    /// Build name from harness.toml [builds]
    #[arg(long, default_value = "stable", add = crate::complete::builds())]
    build: String,
    /// Move the pin to the newest commit of llama_cpp.track (harness.toml)
    #[arg(long, conflicts_with_all = ["git_ref", "pr"])]
    update: bool,
    /// Move the pin to a tag, branch or commit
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

    let host = host_compiler(settings);
    let flags = llama_build::effective_cmake_flags(&build.cmake, host.as_deref());
    let out_dir = cfg.managed_dir(name, &commit);
    let existing =
        read_build_info(&out_dir).filter(|info| info.commit == commit && info.cmake_flags == flags);

    let mut entry = match existing {
        Some(info) if !args.force => {
            info!("already built: {}", out_dir.display());
            info
        }
        _ => {
            let tools = llama_build::tool_versions(&settings.cuda_home, host.as_deref());
            let entry = LockedBuild {
                commit: commit.clone(),
                from: from.clone(),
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
            let started = Instant::now();
            llama_build::build(&BuildSpec {
                git: &git,
                commit: &commit,
                work_dir: &work_dir,
                out_dir: &out_dir,
                cmake_flags: &flags,
                cuda_home: &settings.cuda_home,
                jobs,
                info: &info_text,
            })?;
            info!("built in {:.0?}", started.elapsed());
            entry
        }
    };
    // The pin source may differ from the one recorded with an existing build (e.g. --ref to the same commit).
    entry.from = from;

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
