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
- *Unverified:* that the HF tree API returns LFS sha256 for Xet-backed repos too. If not, hash after download and
  record that.
- Old builds take disk space. `gc` removes builds and files no lock entry references.
