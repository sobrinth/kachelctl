# Risks and technical debt

## Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **llama.cpp flag churn** (renames, removals) | high | launch fails after an update | Pinned builds; `check` against `--help` of the pinned build; old builds kept side by side |
| **llama.cpp consolidating into the unified `llama` binary** (`llama serve/bench/service`) | medium | separate binaries may be deprecated | Backend abstracts the invocation; switching to `llama serve` is a renderer change ([ADR](../decisions/2026_12_14_llama_cpp_as_inference_engine.md)) |
| **Qwen4 is ten days old** | high | wrong templates, re-uploaded GGUFs, llama.cpp bugfixes | Lock pins revisions; template hash in the lock; `quality` suite after updates |
| **`--fit` differs between runs** (depends on free VRAM) | medium | speed varies slightly between starts | Context is pinned, so only the split varies; the chosen split is logged; pin `n-cpu-moe` if needed ([ADR](../decisions/2026_12_14_fit_policy.md)) |
| Router mode maturity (new feature) | medium | odd behaviour with swaps | Single model is the default; router is opt-in |
| Community (abliterated) models | medium | quality, provenance | Marked as `provenance = "community"`; sha256 pinned; used only on request |
| hf-hub crate gaps (env vars ignored, Xet performance) | low | slow or failed downloads | Explicit token/cache config; fallback to `hf` CLI |
| Rolling distro toolchain (gcc newer than nvcc supports) | medium | build fails after a system update | Use `NVCC_CCBIN` from Arch's cuda package; toolchain recorded in the lock; `doctor` checks it |
| Config dir not versioned | high until fixed | loss of config, lock, bench history | keep `~/.config/kachelctl` in git, e.g. a dotfiles repo (chapter 7) |

## Unverified assumptions (to test in phases 2–4)

- Slot save/restore (`--slot-save-path`) with the recurrent state of a hybrid model.
- Whether `--fit` accounts for `--moe-cache-mib`.
- Whether `--api-key` covers `/metrics` and `/slots`.
- How the separate MTP file of some community repos (e.g. Qwara abliterated) is loaded (`--shard` or a draft model).
- Benefit of thread pinning to the V-cache CCD (CPUs 0–7) vs all 16 cores.

## Technical debt

- `serve --router` needs every model on one build; a model on another build is left out.
- `bench` measures generation with a short context; speed at depth (a filled 128k context) is not measured yet.
- `bench --sweep` has no automatic "tightest split that survives" search (phase 0 autotune stage 5); sweep a range
  and add the margin by hand.
