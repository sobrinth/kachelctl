# Flat model store in `~/models`, excluded from backups

Status: accepted

## Context

Model files are large (tens to hundreds of GB) and re-downloadable. Most tools (llama.cpp `-hf`, llamactl,
llamastash, RamaLama) use the Hugging Face cache layout (`blobs/`, `snapshots/<rev>/`, `refs/`), which dedupes files
and lets `llama -hf`/`--cache-list` find them. The owner wants models in `~/models`. `/home` is btrfs with zstd
compression. The restic backup (`/etc/restic/paths`) covers only irreplaceable data.

## Decision Drivers

- *Human-browsable paths*: `ls ~/models/unsloth/…` shows the real files.
- *Pinning is already in the lock*: the HF cache's revision handling is not needed for reproducibility.
- *Disk efficiency*: GGUFs barely compress. Qwen4's n-gram table is read in small random pieces, so decompressing
  btrfs extents would add work on every read.
- *Backup scope*: don't spend remote backup space on re-downloadable data.

## Considered Options

- **HF cache layout** (`LLAMA_CACHE=~/models`): interoperable and deduped, but hash-named blobs and symlinks, and
  revisions duplicate files on update.
- **Flat `~/models/<org>/<repo>/<path>`**: simple, readable, one revision at a time per path.

## Decision

- Use the flat layout `~/models/<org>/<repo>/<path as in the repo>`, pinned and verified by `kachel.lock`.
- `~/models` has btrfs compression switched off (`btrfs property set ~/models compression none`, done 2026-12-14).
  Checksums stay on.
- `~/models` is **not** backed up (it is not in `/etc/restic/paths`, by design). Recovery is `kachelctl pull`.

## Consequences

- No dedupe across revisions. `pull --update` replaces files in place, and the old revision is gone unless kept
  elsewhere.
- `llama -hf …` and `--cache-list` won't see these models. kachelctl always passes explicit paths.
- If interop becomes important, an `export`/symlink view into the HF layout can be added without moving files.
