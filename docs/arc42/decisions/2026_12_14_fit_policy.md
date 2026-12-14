# GPU/CPU split: `--fit` with a pinned context, optional pinned split

Status: accepted

## Context

llama.cpp's `--fit` (on by default) chooses any unset placement parameters (GPU layers, expert offload, context) from
the VRAM that is free at startup. The desktop shares the GPU, so free VRAM varies. Reproducibility argues for fixed
values. Robustness argues for `--fit`. Two technical facts matter:
- `--fit` aborts as soon as any `override-tensor` is set (`common/fit.cpp`). Phase 0 hit this: the default start would
  have put the whole model on the GPU and run out of memory.
- `--fit` accounts for the MTP draft context; a manual `n-cpu-moe` from llama-bench does not.

## Decision Drivers

- *Starts must not fail* when the desktop uses a bit more VRAM.
- *Same behaviour between runs* where it matters (context length, which clients depend on).
- *Speed* close to the best measured split.

## Decision

- **Context is always pinned** (`ctx-size` = `capabilities.context`), so `--fit` only chooses the split.
- **`--fit` is the default**, with `fit-target` (default 1536 MiB) as headroom. The split it picks is logged on every
  start, and `kachelctl plan` shows it in advance (`llama-fit-params`).
- A model may **pin the split** (`n-cpu-moe = N`, rendered with `fit = off` and `n-gpu-layers = all`) when `bench`
  shows a measurable gain.
- `override-tensor` is not used together with `--fit`. `check` warns about it.

## Consequences

- With `--fit`, two starts can differ by a layer or two of offload: slightly different speed, identical output
  semantics.
- Pinned splits can fail when VRAM is tight. That failure is loud, which is preferable to being silently slow.
