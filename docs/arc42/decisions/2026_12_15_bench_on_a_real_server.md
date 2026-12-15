# `bench` measures a real llama-server, not llama-bench

Status: accepted

## Context

The roadmap planned `bench` as a wrapper around llama-bench sweeps. The phase 0 tuning runs (2026-12-14, docs/tuning)
showed where llama-bench misleads for this setup:

- llama-bench cannot run speculative decoding, so MTP (+9% prose, +21% code here) is invisible to it.
- Its ranking of `--fit` against pinned `n-cpu-moe` splits did not match the server's.
- Some configurations load and pass llama-bench, then run out of VRAM in the server: CUDA buffers such as the cuBLAS
  workspace and MTP buffers are allocated lazily under load.

## Decision Drivers

- *Measure what is used*\
  The number should describe `kachelctl serve <model>`, with all its args.
- *Comparable over time*\
  The exit criterion of phase 3: an llama.cpp update shows speed and quality deltas.

## Considered Options

- llama-bench sweeps: fast (no server start), but blind to MTP and to failures under load.
- A real server per variant: about 1 minute per variant (7 s load from the page cache, fixed workloads), measures
  exactly the served configuration.

## Decision

- `kachelctl bench` starts llama-server with the model's resolved args (plus `--set` / `--sweep` overrides), measures
  fixed workloads from `prompts/quality.toml` (prose and code generation at temperature 0 with thinking off, a fixed
  long prompt sent twice), and records tok/s, MTP acceptance, prompt-cache reuse, load time and VRAM.
- A variant that does not load or crashes during the measurement is recorded as failed.
- Every record goes to `bench/<model>.jsonl` with build commit, file hashes, resolved args and machine context, and is
  compared with the last record of the same model, variant and workload (`prompts_sha`).

## Consequences

- Sweeps are slower than llama-bench; a 5-value split sweep takes about 6 minutes.
- The workload text is frozen (`prompts/long.md`); changing it starts a new comparison series.
- The bash tuning scripts (autotune, bench, kv-compare) were removed: their steps are `bench --sweep` and `quality`
  calls. The results of the old runs stay in docs/tuning.
