# Risks and technical debt

## Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **llama.cpp flag churn** (renames, removals) | high | launch fails after an update | Pinned builds; `check` against `--help` of the pinned build; old builds kept side by side |
| **llama.cpp consolidating into the unified `llama` binary** (`llama serve/bench/service`) | medium | separate binaries may be deprecated | Backend abstracts the invocation; switching to `llama serve` is a renderer change ([ADR](../decisions/2026_12_14_llama_cpp_as_inference_engine.md)) |
| **Qwen4 is new** (released 2026-12-04) | high | wrong templates, re-uploaded GGUFs, llama.cpp bugfixes | Lock pins revisions; template hash in the lock; `quality` suite after updates |
| **`--fit` differs between runs** (depends on free VRAM) | medium | speed varies slightly between starts | Context is pinned, so only the split varies; the chosen split is logged; pin `n-cpu-moe` if needed ([ADR](../decisions/2026_12_14_fit_policy.md)) |
| Router mode maturity (new feature) | medium | odd behaviour with swaps | Single model is the default; router is opt-in |
| Community (abliterated) models | medium | quality, provenance | Marked as `provenance = "community"`; sha256 pinned; used only on request |
| Hugging Face API changes (own client) | low | `pull` fails | Small surface (revision, tree, resolve); resumable downloads; lock keeps existing files usable |
| Rolling distro toolchain (gcc newer than nvcc supports) | medium | build fails after a system update | Use `NVCC_CCBIN` from Arch's cuda package; toolchain recorded in the lock; `doctor` checks it |
| Config dir not versioned | high until fixed | loss of config, lock, bench history | keep `~/.config/kachelctl` in git, e.g. a dotfiles repo (chapter 7) |

## Unverified assumptions

- Whether `--fit` accounts for `--moe-cache-mib` (the tuned profiles pin `n-cpu-moe`, so `--fit` is off for them).
- Whether `--api-key` covers `/metrics` and `/slots`.

Resolved: slot save/restore works with the hybrid model's recurrent state (2026-12-15); the Qwara abliterated quant
carries its MTP head in the main file; thread pinning to the V-cache CCD gave no gain over 16 threads.

## Technical debt

- `serve --router` needs every model on one build; a model on another build is left out.
- `bench` measures generation with a short context; speed at depth is measured by `scripts/tune-context.sh`, not by
  `bench` itself.
- `bench --sweep` has no automatic "tightest split that survives" search (phase 0 autotune stage 5); sweep a range
  and add the margin by hand.
