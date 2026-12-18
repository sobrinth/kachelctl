# Lock file for llama.cpp builds and model files

Status: accepted

## Context

llama.cpp master changes several times a day. Hugging Face repos are re-uploaded under the same names (template
fixes, requants). The goal is that the same repo state gives the same setup, and that updates are deliberate and
reversible.

## Decision Drivers

- *Reproducibility* across disk loss and reinstall.
- *Deliberate updates* with a reviewable diff.
- *Cheap rollback*.
- *Detect silent changes* (re-uploads, template edits, toolchain changes).

## Decision

`kachel.lock` (TOML, generated, committed) records:
- **per build**: name, git commit, cmake flags, nvcc/gcc/driver versions;
- **per model file**: repo, revision (commit sha), path, size, sha256 (from the HF API's LFS metadata, verified after
  download), and per model a hash of the effective chat template.

Commands use the locked state by default. Only `build --update` / `pull --update` (or `--ref`/`--pr`) move it.
Builds go into per-commit directories, so rolling back is a `git checkout` of the lock plus selecting an existing
build. sha256 is computed at `pull`/`verify`; `serve` only checks size and mtime against a cache of verified hashes.

## Consequences

- A model that is not on Hugging Face (an imported local GGUF) gets a lock entry with sha256 only (`import`).
- Verified 2026-12-15: the HF tree API returns the LFS sha256 (`lfs.oid`) for Xet-backed repos too.
- Old builds take disk space. `gc` removes builds and files no lock entry references.

## Amendments

- 2026-12-15 (implemented for builds): `kachel.lock` is a tooling file (no comments, flat entries):
  `version = 1` and one `[builds.<name>]` table per build with `commit`, `from` (track branch, tag, `pr/N` or
  `checkout`), `cmake_flags` (effective, incl. `CMAKE_CUDA_HOST_COMPILER`) and plain version strings `nvcc`, `cuda` (pacman
  package providing nvcc and the runtime libraries the binaries load), `cxx`, `cmake`, `driver`. Model file entries come with `pull` (phase 2). Each build dir carries the same record as
  `build-info.toml`, so an existing build is re-adopted into the lock without compiling.
- 2026-12-15: kachelctl's own commit is not in the lock while tool and config share this repo (the commit
  containing the lock already identifies it). It is embedded in the binary (`--version`, `doctor`:
  `kachelctl.stale`). If kachelctl is ever distributed separately from the config repo, add a `generator` field.
- 2026-12-15 (implemented for model files): `[files."<org>/<repo>/<path>"]` with `repo`, `revision` (commit),
  `size`, `sha256` and, for GGUFs with a chat template, `template_sha256`. Keyed by path below `models_dir` because
  variants share files. All files matching `source.include` are pinned (also shards not named in `files`).
- 2026-12-17 (builds from release archives): a build with `releases = "owner/repo"` in `harness.toml` takes its source
  from the release asset `llama.cpp-source-commit-<sha>.tar.gz` and adds `archive` (URL) and `archive_sha256` to its lock
  entry; `from` is the release tag. Reason: Unsloth's fork publishes its merged tree only there, the commit is not in
  git and the release tag points to another tree. The sha256 comes from the GitHub API when the pin moves and is checked
  on every download. The archive stays in the work dir, but if the release is deleted a new machine cannot rebuild it.
- 2026-12-18: "committed" means with the config dir (`~/.config/kachelctl`, versioned on its own), no longer in
  this repo ([config dir ADR](2026_12_18_config_dir_outside_the_repo.md)).
