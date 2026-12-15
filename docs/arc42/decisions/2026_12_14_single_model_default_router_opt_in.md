# `serve` runs one model by default; router mode is opt-in

Status: accepted

## Context

llama-server can run one model (`-m`) or act as a router: one process on the port, one child per model, loaded when a
request names it, with least-recently-used unloading. On a 16 GB GPU, one Qwen4-class model fills the GPU. Switching
models in the router is a full reload (tens of seconds). Variants such as `qwen4` and `qwen4-fast` would be separate
children. The router assumes unlimited host RAM.

## Decision Drivers

- *Predictable resource use* on a GPU that one model fills.
- *Multiple models* should still be possible, e.g. a main model plus a small embedding model.
- *Clients need stable ids* either way.

## Decision

- `kachelctl serve [model]` starts a single model (default model from `harness.toml`).
- `kachelctl serve --router` renders all models (or a named group) into a router preset and starts router mode, with
  `models-max` and an optional memory margin from `harness.toml`.
- Variants that differ only in sampling or thinking are documented as per-request parameters for router use.
- Model ids are the same in both modes.

## Consequences

- Clients that switch models need router mode. Single mode is simpler and more predictable for everyday use.
- Changing the default later is a config change (`serve.mode = "router"`).

## Amendment 2026-12-15 (implementation)

- `[router]` in `harness.toml`: `models_max` (default 1: one 35B model at a time), `memory_margin_mib`, `models`
  (default: every model whose files are present).
- The preset has one complete section per model and no `[*]`; the default model is loaded at startup.
- Measured: switching `qwen4` → `qwen4-fast` with warm page cache took about 8 s including the answer.
