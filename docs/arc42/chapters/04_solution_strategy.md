# Solution strategy and roadmap

## Strategy

| Quality goal | Approach |
|---|---|
| Reproducibility | A **lock file** pins the llama.cpp commit, build flags and toolchain, and the HF revision and sha256 of every model file ([ADR](../decisions/2026_12_14_lock_file_for_builds_and_models.md)). |
| Stability | Updates only via explicit `--update`. No hidden state: everything is derived from files in the config dir. The GPU/CPU split is either computed by `--fit` with a fixed context, or pinned ([ADR](../decisions/2026_12_14_fit_policy.md)). |
| Extensibility | **Configuration, not code:** a typed `models.toml` holds sources and capabilities, plus a **free-form map of llama.cpp flags** rendered to argv or router INI ([ADR](../decisions/2026_12_14_toml_registry_rendered_to_llama_args.md)). Variants inherit from each other. Several llama.cpp builds can live side by side. |
| Transparency | Every launch logs its full command. `check` validates flags against the pinned build. Benchmarks are stored with their full context. |
| Operability | `serve` is a foreground supervisor, systemd-ready from day one ([ADR](../decisions/2026_12_14_systemd_ready_foreground_supervisor.md)). |

Core idea: **kachelctl is the layer upstream does not have.** llama.cpp now ships a router, a unified `llama` binary
with `serve`/`bench`/`fit-params`/`service`, and HF downloads. kachelctl does not duplicate these. It adds what they
lack: a typed, versioned registry; pinning and verification; side-by-side builds; benchmark history; validation
([ADR](../decisions/2026_12_14_thin_orchestrator_no_bindings_no_proxy.md)); and admission control that keeps
parallel agent requests from overflowing the shared KV pool
([ADR](../decisions/2026_12_17_kv_admission_coordinator.md)).

## Prior art and what was taken from it

Surveyed 2026-12-14. Details are in the ADRs.

| Project | Taken | Left out |
|---|---|---|
| llama.cpp router / `llama` app | Use directly: model routing, LRU unload, memory margin, idle sleep, `fit-params` | Hand-edited preset INI as source of truth (unknown keys are hard errors) |
| [llamastash](https://github.com/llamastash/llamastash) (Rust) | Side-by-side builds, `doctor` with stable finding ids, `--json` on every command, GGUF inspection, mmproj pairing | Its proxy, and "last-params" hidden state |
| [ggrun](https://github.com/raketenkater/ggrun) (Go) | Pre-launch plan via `llama-fit-params`, cgroup scope with `MemoryMax` via `systemd-run`, PR builds on demand | — |
| [Lemonade](https://github.com/lemonade-sdk/lemonade) | Backend versions pinned with sha256; **per-architecture defaults** layer | — |
| [llamactl](https://github.com/lordmathis/llamactl), [LocalAI](https://github.com/mudler/LocalAI) | Readiness timeouts, watchdog for hung backends | Web dashboard |
| [RamaLama](https://github.com/containers/ramalama) | GC of unreferenced files, unit-file generation | Containers, transports other than HF |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) (Rust) | TOML where each key is a CLI flag; multi-model config; possible second backend later | As engine **for now** (x86 CPU-offloaded MoE experts broken or slow, #2492/#2557) |
| [aihub-core](https://github.com/bbvch-ai/aihub-core) | Capability schema (context, tools, vision, reasoning, sampling defaults); long health start periods; this documentation format | Everything else (a consumer platform on LiteLLM/vLLM) |

## Roadmap

| Phase | Content | Done when |
|---|---|---|
| 0 ✅ | Bash scripts + `CHECKLIST.md`. Qwen4 runs, tuned by hand | the model answers on :8642 |
| 1a ✅ | Workspace; `config` crate (`models.toml`, `harness.toml`, inheritance, layering, policies); `gguf` (architecture); `list`, `check`, `serve` (single model, supervised) | `kachelctl serve` replaces `serve.sh` (2026-12-15) |
| 1b ✅ | Lock (builds); `build` (pinned, per-commit dirs, own worktree), `doctor` | `kachelctl build && kachelctl check` passes on a clean checkout |
| 2 ✅ | `pull` (sha256-verified), `inspect` (GGUF), `run`, `serve --router`, `status`, `ask`, completions, `--set` | `serve.sh`, `profiles/`, `download.sh`, `ask.sh` deleted (2026-12-15); the tuning scripts read models via kachelctl until phase 3 |
| 3 ✅ | `bench` on a real server (ADR) with stored history and full context, `--sweep`, `--apply`; `quality` (KL divergence vs stored reference logits with a control run, prompt suite) | an llama.cpp update shows speed and quality deltas; all bash scripts removed (2026-12-15) |
| 4 ✅ | Serving features: `--cache-ram` size, context checkpoints, speculative decoding (`draft-mtp`, `ngram-*`), slot save/restore (KV to disk), `--sleep-idle-seconds`, metrics | measured in docs/tuning/qwen4.md (2026-12-15): `ngram-mod` adopted, `kachelctl slot`, `bench --scenario cache`; cache defaults confirmed |
| 5 | `start`/`stop`/`logs` (transient user unit) ✅, `service install` (user unit at login), `import`, `du`/`gc`, cgroup containment, client snippets, optional second engine | as needed |

`serve` was moved ahead of the lock and `build` (phase 1a) so that daily use moves to kachelctl early. Since
phase 1b the bash scripts took their binaries from `kachelctl bin`; phase 2 removed the serving scripts and phase 3
the tuning scripts. The scripts in `scripts/` since then are experiments that only drive kachelctl.
