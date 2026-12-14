# Rust workspace and crate stack

Status: accepted

## Context

The owner prefers Rust and has established conventions (github.com/sobrinth): edition 2024 workspaces,
`[workspace.dependencies]`, serde + toml with `deny_unknown_fields`, thiserror, tracing, tokio, reqwest with rustls,
strict clippy. kachelctl needs a multi-command CLI, process supervision, HTTP, HF downloads and GGUF reading.

## Decision Drivers

- *Consistency* with the owner's other projects.
- *Few, well-maintained dependencies*.
- *systemd and Linux integration*.

## Decision

| Need | Crate |
|---|---|
| CLI, completions | `clap` (derive), `clap_complete` |
| Config | `serde`, `toml` (`deny_unknown_fields`) |
| Errors | `thiserror` 2 |
| Logging | `tracing`, `tracing-subscriber` (env-filter) |
| Async, processes, signals | `tokio` (process, signal, macros, rt-multi-thread), `process-wrap` (process groups, tree kill) |
| HTTP | `reqwest` 0.12 (rustls, no default features) |
| Hugging Face | `hf-hub` 1.0 (async, Xet; token and dir passed explicitly), `sha2` |
| GPU info | `nvml-wrapper` (instead of parsing nvidia-smi) |
| systemd | `sd-notify` |
| GGUF | own minimal header reader (others do the same; `gguf-rs-lib` to evaluate) |
| later TUI | `ratatui` + `crossterm` |

Workspace layout: `crates/{kachelctl,config,backend,hub,gguf}`, edition 2024, `resolver = "3"`, rustfmt max_width 110,
clippy denies `unwrap_used`/`expect_used`/`panic`/`todo`, `[profile.release] strip = true`.

## Consequences

- `clap` is new compared to the owner's existing repos. It was accepted (2026-12-14).
- `nvml-wrapper` links the NVIDIA driver library at runtime. On machines without it, `status` degrades gracefully.
