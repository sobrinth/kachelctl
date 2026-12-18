//! Embeds the git commit kachelctl is built from, for `--version` and `doctor` (kachelctl.stale).
//!
//! KACHELCTL_GIT_COMMIT: full commit or empty (no git). KACHELCTL_GIT_DIRTY: "1" if the tool's sources
//! (crates/, Cargo.toml, Cargo.lock) had uncommitted changes. KACHELCTL_VERSION: `0.1.0 (abc1234[-dirty])`.
//! KACHELCTL_SOURCE_DIR: the repo the binary was built from.

use std::path::Path;
use std::process::Command;

const SOURCES: &[&str] = &["crates", "Cargo.toml", "Cargo.lock"];

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(root).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let root = Path::new(&manifest).join("../..");

    if let Some(git_dir) = git(&root, &["rev-parse", "--absolute-git-dir"]) {
        println!("cargo:rerun-if-changed={git_dir}/HEAD");
        println!("cargo:rerun-if-changed={git_dir}/index");
        if let Some(head_ref) = git(&root, &["symbolic-ref", "-q", "HEAD"]) {
            println!("cargo:rerun-if-changed={git_dir}/{head_ref}");
        }
    }
    for source in SOURCES {
        println!("cargo:rerun-if-changed={}", root.join(source).display());
    }

    let commit = git(&root, &["rev-parse", "HEAD"]).unwrap_or_default();
    let mut status_args = vec!["status", "--porcelain", "--"];
    status_args.extend(SOURCES);
    let dirty = git(&root, &status_args).is_some_and(|s| !s.is_empty());

    let short = commit.get(..7).unwrap_or("unknown");
    let version = format!(
        "{} ({short}{})",
        std::env::var("CARGO_PKG_VERSION").unwrap_or_default(),
        if dirty { "-dirty" } else { "" }
    );
    println!("cargo:rustc-env=KACHELCTL_GIT_COMMIT={commit}");
    println!(
        "cargo:rustc-env=KACHELCTL_GIT_DIRTY={}",
        if dirty { "1" } else { "" }
    );
    println!("cargo:rustc-env=KACHELCTL_VERSION={version}");
    // Where it was built from, so `doctor` can tell a stale install from any config dir.
    let source = root
        .canonicalize()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    println!("cargo:rustc-env=KACHELCTL_SOURCE_DIR={source}");
}
