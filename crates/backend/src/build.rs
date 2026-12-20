//! Building llama.cpp from source.
//!
//! Each build name has a persistent work area `<work>/src` (a detached git worktree of the shared
//! checkout) and `<work>/cmake` (the cmake tree, kept for incremental rebuilds). The binaries are
//! copied into the per-commit output dir, so old builds keep working after the work tree moves on.
//! llama.cpp is built with `BUILD_SHARED_LIBS=OFF`, so the binaries only need system libraries.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::{Error, Result};

/// The binaries kachelctl uses (and builds).
pub const TARGETS: &[&str] = &[
    "llama-server",
    "llama-cli",
    "llama-bench",
    "llama-fit-params",
    "llama-perplexity",
    "llama-batched-bench",
];

/// Written next to `bin/` in every output dir.
pub const BUILD_INFO: &str = "build-info.toml";

/// git, run against one repository.
#[derive(Debug, Clone)]
pub struct Git {
    repo: PathBuf,
}

impl Git {
    pub fn new(repo: impl Into<PathBuf>) -> Self {
        Git { repo: repo.into() }
    }

    /// Clones `remote` into `dir` (blobless) unless it is already a git checkout.
    pub fn ensure_clone(dir: &Path, remote: &str) -> Result<Git> {
        if !dir.join(".git").exists() {
            if let Some(parent) = dir.parent() {
                fs::create_dir_all(parent).map_err(io(format!("creating {}", parent.display())))?;
            }
            let mut cmd = Command::new("git");
            cmd.args(["clone", "--filter=blob:none", remote]).arg(dir);
            run_inherit(&mut cmd, "git clone")?;
        }
        Ok(Git::new(dir))
    }

    pub fn head(&self) -> Result<String> {
        self.resolve("HEAD")
    }

    /// Full commit id of a revision (`origin/master`, a tag, a sha).
    pub fn resolve(&self, rev: &str) -> Result<String> {
        self.output(&["rev-parse", "--verify", "--quiet", &format!("{rev}^{{commit}}")])
    }

    pub fn fetch(&self) -> Result<()> {
        self.output(&["fetch", "--quiet", "--tags", "--force", "origin"])
            .map(drop)
    }

    /// Fetches a pull request head and returns its commit.
    pub fn fetch_pr(&self, number: u32) -> Result<String> {
        self.output(&["fetch", "--quiet", "origin", &format!("pull/{number}/head")])?;
        self.resolve("FETCH_HEAD")
    }

    /// `abc1234 2026-12-14 subject` for log output.
    pub fn describe(&self, commit: &str) -> Result<String> {
        self.output(&["log", "-1", "--format=%h %cs %s", commit])
    }

    /// Detached worktree at `commit` in `dir`: created, or moved to the commit (local changes discarded).
    pub fn worktree_at(&self, dir: &Path, commit: &str) -> Result<()> {
        if dir.join(".git").exists() {
            Git::new(dir).output(&["checkout", "--quiet", "--detach", "--force", commit])?;
        } else {
            self.output(&["worktree", "prune"])?;
            let dir_arg = dir.to_string_lossy();
            self.output(&["worktree", "add", "--quiet", "--detach", &dir_arg, commit])?;
        }
        Ok(())
    }

    fn output(&self, args: &[&str]) -> Result<String> {
        let mut cmd = Command::new("git");
        cmd.arg("-C").arg(&self.repo).args(args);
        let what = format!("git {}", args.join(" "));
        let out = cmd.stdin(Stdio::null()).output().map_err(io(what.clone()))?;
        if !out.status.success() {
            return Err(Error::Failed {
                what,
                detail: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
            });
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    }
}

/// Where the source tree comes from.
#[derive(Debug, Clone, Copy)]
pub enum Source<'a> {
    Git {
        git: &'a Git,
        commit: &'a str,
    },
    /// A (verified) tar.gz with one top-level directory.
    Archive(&'a Path),
}

/// Everything needed to build one commit.
#[derive(Debug, Clone)]
pub struct BuildSpec<'a> {
    pub source: Source<'a>,
    /// Persistent work area of this build name (`src/`, `cmake/`).
    pub work_dir: &'a Path,
    /// Final per-commit output dir (`bin/`, `build-info.toml`).
    pub out_dir: &'a Path,
    /// Effective cmake flags (see [`effective_cmake_flags`]).
    pub cmake_flags: &'a [String],
    /// Patches applied to the source after checkout/extraction, in order (harness.toml
    /// `[builds.X] patches`); empty for a plain build of the pinned commit.
    pub patches: &'a [PathBuf],
    pub cuda_home: &'a Path,
    pub jobs: usize,
    /// Content of `build-info.toml`.
    pub info: &'a str,
}

/// The configured flags plus `CMAKE_CUDA_HOST_COMPILER` if a host compiler is known and not set.
pub fn effective_cmake_flags(flags: &[String], host_compiler: Option<&Path>) -> Vec<String> {
    let mut flags = flags.to_vec();
    if let Some(cxx) = host_compiler
        && !flags.iter().any(|f| f.starts_with("-DCMAKE_CUDA_HOST_COMPILER="))
    {
        flags.push(format!("-DCMAKE_CUDA_HOST_COMPILER={}", cxx.display()));
    }
    flags
}

/// Checks out, configures, builds and installs. cmake output goes to the terminal.
pub fn build(spec: &BuildSpec<'_>) -> Result<()> {
    let src = spec.work_dir.join("src");
    let tree = spec.work_dir.join("cmake");
    fs::create_dir_all(spec.work_dir).map_err(io(format!("creating {}", spec.work_dir.display())))?;
    match spec.source {
        Source::Git { git, commit } => git.worktree_at(&src, commit)?,
        Source::Archive(archive) => extract(archive, &src)?,
    }
    // The source is always pristine here (a worktree is moved to the commit, an archive re-extracted),
    // so the patches apply cleanly or the build fails: rebase them on the new source.
    for patch in spec.patches {
        apply_patch(&src, patch)?;
    }

    // Re-configure from scratch when the flags changed, so removed options don't linger in the cache.
    let flags_file = spec.work_dir.join("cmake-flags.txt");
    let flags_text = spec.cmake_flags.join("\n");
    let fresh = fs::read_to_string(&flags_file)
        .map(|old| old != flags_text)
        .unwrap_or(true);

    let mut configure = cmake(spec.cuda_home);
    if fresh {
        configure.arg("--fresh");
    }
    configure
        .arg("-S")
        .arg(&src)
        .arg("-B")
        .arg(&tree)
        .args(spec.cmake_flags);
    run_inherit(&mut configure, "cmake configure")?;
    fs::write(&flags_file, &flags_text).map_err(io(format!("writing {}", flags_file.display())))?;

    let mut compile = cmake(spec.cuda_home);
    compile
        .arg("--build")
        .arg(&tree)
        .arg(format!("-j{}", spec.jobs))
        .arg("--target")
        .args(TARGETS);
    run_inherit(&mut compile, "cmake --build")?;

    install(&tree.join("bin"), spec.out_dir, spec.info)
}

/// Replaces `src` with the content of `archive`. `-m`: the files get the current time, otherwise make would take
/// objects of an earlier archive for newer than the changed sources.
fn extract(archive: &Path, src: &Path) -> Result<()> {
    if src.exists() {
        fs::remove_dir_all(src).map_err(io(format!("removing {}", src.display())))?;
    }
    fs::create_dir_all(src).map_err(io(format!("creating {}", src.display())))?;
    let mut tar = Command::new("tar");
    tar.arg("-xzmf")
        .arg(archive)
        .arg("-C")
        .arg(src)
        .arg("--strip-components=1");
    run_inherit(&mut tar, "tar")
}

/// Applies one patch to a prepared source tree. `git apply` works in a git worktree and in a plain
/// directory (an extracted archive), so both source kinds take patches the same way.
fn apply_patch(src: &Path, patch: &Path) -> Result<()> {
    let mut cmd = Command::new("git");
    cmd.current_dir(src).arg("apply").arg("-p1").arg(patch);
    run_inherit(&mut cmd, &format!("applying patch {}", patch.display()))
}

/// Copies the targets into `<out>/bin` via a temp dir, replacing an existing `out`.
fn install(built: &Path, out: &Path, info: &str) -> Result<()> {
    let name = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = out.with_file_name(format!(".{name}.tmp"));
    if tmp.exists() {
        fs::remove_dir_all(&tmp).map_err(io(format!("removing {}", tmp.display())))?;
    }
    let bin = tmp.join("bin");
    fs::create_dir_all(&bin).map_err(io(format!("creating {}", bin.display())))?;
    for target in TARGETS {
        let from = built.join(target);
        fs::copy(&from, bin.join(target)).map_err(io(format!("copying {}", from.display())))?;
    }
    let info_path = tmp.join(BUILD_INFO);
    fs::write(&info_path, info).map_err(io(format!("writing {}", info_path.display())))?;
    if out.exists() {
        fs::remove_dir_all(out).map_err(io(format!("removing {}", out.display())))?;
    }
    fs::rename(&tmp, out).map_err(io(format!("moving {} to {}", tmp.display(), out.display())))
}

/// cmake with the CUDA toolkit first in PATH.
fn cmake(cuda_home: &Path) -> Command {
    let mut cmd = Command::new("cmake");
    cmd.env("PATH", path_with(&cuda_home.join("bin")))
        .env("CUDA_PATH", cuda_home);
    cmd
}

fn path_with(dir: &Path) -> OsString {
    let mut parts = vec![dir.to_owned()];
    if let Some(path) = std::env::var_os("PATH") {
        parts.extend(std::env::split_paths(&path));
    }
    std::env::join_paths(parts).unwrap_or_default()
}

fn run_inherit(cmd: &mut Command, what: &str) -> Result<()> {
    let status = cmd.stdin(Stdio::null()).status().map_err(io(what.to_owned()))?;
    if status.success() {
        Ok(())
    } else {
        Err(Error::Failed {
            what: what.to_owned(),
            detail: status.to_string(),
        })
    }
}

fn io(context: String) -> impl FnOnce(std::io::Error) -> Error {
    move |source| Error::Io { context, source }
}

/// Versions of the build tools, best effort (`None` if a tool is missing).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolVersions {
    pub nvcc: Option<String>,
    /// Version of the package that owns nvcc (pacman, e.g. `13.5.1-1`). It also provides the CUDA
    /// runtime libraries the binaries load, so it changes runtime behaviour even without a rebuild.
    pub cuda: Option<String>,
    /// Host compiler version, e.g. `16.2.1`.
    pub cxx: Option<String>,
    pub cmake: Option<String>,
    pub git: Option<String>,
}

pub fn tool_versions(cuda_home: &Path, host_compiler: Option<&Path>) -> ToolVersions {
    let cxx = host_compiler.unwrap_or(Path::new("g++"));
    ToolVersions {
        nvcc: stdout(&cuda_home.join("bin/nvcc"), &["--version"]).and_then(|out| parse_nvcc(&out)),
        cuda: package_version(&cuda_home.join("bin/nvcc")),
        cxx: stdout(cxx, &["-dumpfullversion"]).map(|v| v.trim().to_owned()),
        cmake: stdout(Path::new("cmake"), &["--version"]).and_then(|out| last_word_of_first_line(&out)),
        git: stdout(Path::new("git"), &["--version"]).and_then(|out| last_word_of_first_line(&out)),
    }
}

/// Version of the pacman package owning `file` (`... is owned by cuda 13.5.1-1` → `13.5.1-1`).
/// `None` without pacman or for unowned files.
fn package_version(file: &Path) -> Option<String> {
    let out = Command::new("pacman")
        .arg("-Qo")
        .arg(file)
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_owner_version(&String::from_utf8_lossy(&out.stdout))
}

fn parse_owner_version(out: &str) -> Option<String> {
    let owner = out.lines().next()?.split_once(" is owned by ")?.1;
    owner.split_whitespace().nth(1).map(str::to_owned)
}

/// `Cuda compilation tools, release 13.5, V13.5.79` → `13.5.79`.
fn parse_nvcc(out: &str) -> Option<String> {
    let line = out.lines().find(|l| l.contains("release"))?;
    Some(line.rsplit_once(", V")?.1.trim().to_owned())
}

fn last_word_of_first_line(out: &str) -> Option<String> {
    out.lines().next()?.split_whitespace().last().map(str::to_owned)
}

fn stdout(program: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_versions() {
        let nvcc = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 13.5, V13.5.79\n\
                    Build cuda_13.5.r13.5/compiler.39514324_0\n";
        assert_eq!(parse_nvcc(nvcc).as_deref(), Some("13.5.79"));
        assert_eq!(
            last_word_of_first_line("cmake version 4.5.1\n\nCMake suite").as_deref(),
            Some("4.5.1")
        );
        assert_eq!(
            parse_owner_version("/opt/cuda/bin/nvcc is owned by cuda 13.5.1-1\n").as_deref(),
            Some("13.5.1-1")
        );
        assert_eq!(parse_owner_version("error: No package owns /x\n"), None);
    }

    #[test]
    fn host_compiler_flag() {
        let flags = vec!["-DGGML_CUDA=ON".to_owned()];
        let with = effective_cmake_flags(&flags, Some(Path::new("/usr/bin/g++")));
        assert_eq!(
            with,
            ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++"]
        );
        assert_eq!(effective_cmake_flags(&with, Some(Path::new("/other"))), with);
        assert_eq!(effective_cmake_flags(&flags, None), flags);
    }
}
