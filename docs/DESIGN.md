# Local LLM harness: design proposal

Status: **proposal**, nothing implemented yet. The bash scripts in the repo root are phase 0 and keep working until each part has a Rust replacement.

## Goals

- **Reproducible.** One command rebuilds the same llama.cpp commit and fetches the same model files, with the same checksums and the same launch flags. Everything that defines the setup is in this git repo.
- **Model-agnostic and extensible.** Adding a model means adding a config entry, not writing code. Qwen4 is just the first entry.
- **Stable.** Updates (llama.cpp, model revisions) happen only when explicitly asked for, are recorded in a lock file, and can be rolled back by checking out an older commit.
- **Thin.** llama.cpp does the inference and serving. The harness configures, builds, downloads, launches, observes and benchmarks.

### Non-goals (for now)

- **Writing an inference engine or linking llama.cpp in-process.** Rust bindings (llama-cpp-2) lag behind upstream, break without semver, and would lose llama-server's API, web UI and router.
- **Multi-user or multi-GPU scheduling.** The target is one workstation and one GPU.
- **Replacing llama-server's HTTP API.** Clients talk to llama-server directly. A proxy is only worth adding if it gives something concrete.

## Architecture

```
                 ┌──────────────── git repo (this) ────────────────┐
                 │ harness.toml     machine: paths, GPU arch, port │
                 │ models.toml      registry: sources, files,       │
                 │                  capabilities, launch args       │
                 │ harness.lock     pinned llama.cpp commit,        │
                 │                  HF revisions, sha256 per file   │
                 │ bench/*.jsonl    benchmark results (+ build id)  │
                 └───────────────┬─────────────────────────────────┘
                                 │ read / validate
                           ┌─────▼─────┐
                           │  llmctl   │  (working name; Rust CLI)
                           └─┬───┬───┬─┘
         build/pin ┌─────────┘   │   └───────────┐ pull/verify
                   ▼             ▼ render+spawn   ▼
        ~/.local/src/llama.cpp   llama-server     ~/models/<org>/<repo>/…
        (cmake, CUDA sm_120)     single model or  (hf-hub, sha256-checked)
                                 router (--models-preset INI, generated)
```

### The key decision: our TOML is the source of truth, llama.cpp's preset INI is generated

llama-server's router mode (`--models-preset file.ini`) uses one INI section per model, with keys that are llama-server flags. It also handles lazy loading, LRU unloading (`--models-max`, `--models-memory-margin`), idle sleep, and memory estimates. We want to use all of that, but the INI cannot be the source of truth:

- **Unknown keys are a hard error** (`common/preset.cpp`), so download sources, checksums and capabilities can't live in it.
- **It has no typing or inheritance** beyond the global `[*]` section.

So `models.toml` holds everything, and `llmctl` **renders** it:

- **Router mode:** a generated `models.ini` in the state directory, plus `llama-server --models-preset …`.
- **Single-model mode:** an argv for one `llama-server -m …`, used for debugging, benchmarking and pinned setups.
- **Later:** a config for a second backend, LiteLLM/aihub-core `model_info` entries, and so on.

Launch flags stay as a **free-form map of llama-server long flag names**. They are not a Rust struct per flag, because llama.cpp renames flags often (the spec-decoding flags were renamed recently). Mistakes are caught by `llmctl check`, which validates every key against `llama-server --help` of the *pinned* build. That way flag changes never need a code change, but are still caught before launch.

### `models.toml` (sketch)

```toml
# One entry per servable model. Model ids are what API clients send as "model".

[defaults.args]                 # applies to every model (rendered as the [*] section)
jinja = true
flash-attn = "auto"
parallel = 1
metrics = true

[models.qwen4]
description = "Qwen4-35B-A3B, Unsloth UD-Q4_K_XL, thinking on"
source = { hf = "unsloth/Qwen4-35B-A3B-GGUF", include = ["UD-Q4_K_XL/*"] }
entry = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"   # → -m
capabilities = { context = 65536, tools = true, reasoning = true, vision = false }

[models.qwen4.args]             # llama-server long flags, validated against the pinned build
ctx-size = 65536
override-tensor = "per_layer_token_embd=CPU"
load-mode = "mmap"
lazy-mode = "on"
n-cpu-moe = 20                  # written by `llmctl bench --apply`
temp = 1.0
top-p = 0.95
top-k = 20
reasoning = "on"

[models.qwen4-fast]             # variant: same files, different defaults
inherits = "qwen4"
args = { reasoning = "off", temp = 0.7, top-p = 0.8, presence-penalty = 1.5 }
```

- `inherits` gives variants without copy-paste. It is resolved by llmctl before rendering.
- `capabilities` is borrowed from aihub-core's LiteLLM `model_info` and checked for consistency with the args: `tools = true` requires `jinja`, and `context` must match `ctx-size`. aihub-core has exactly this bug: vLLM started without a tool parser, so `supports_function_calling` had to be turned off.

### `harness.lock` (generated, committed)

```toml
[llama_cpp]
commit = "e80a04c…"   # also records the cmake flags used
[[files]]
repo = "unsloth/Qwen4-35B-A3B-GGUF"
revision = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
path = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
sha256 = "…"
size = 24700000000
```

`llmctl pull` without `--update` fetches exactly what's locked and verifies the sha256, which the Hugging Face Hub exposes for every LFS file. `--update` moves to the newest revision and rewrites the lock. The same applies to `llmctl build --update` for llama.cpp.

## Commands

| command | does |
|---|---|
| `llmctl build [--update \| --ref <ref> \| --pr <n>]` | clone/checkout the locked commit, run cmake with the flags from `harness.toml`, record the commit and flags |
| `llmctl pull [model…] [--update]` | download sources for the models (or all), verify sha256, update the lock |
| `llmctl check` | validate config: unknown flags (against `llama-server --help`), missing files, capability/args consistency |
| `llmctl serve [model]` | no model: router mode with all models. With a model: single model. Supervise the child, wait for `/health` with a long timeout, forward signals, keep logs |
| `llmctl status` | server up?, loaded models (`/v1/models`), VRAM (nvidia-smi), slots (`/slots`), metrics |
| `llmctl bench <model> [--sweep n-cpu-moe=8..28]` | run llama-bench, append results to `bench/<model>.jsonl` together with the build commit, `--apply` writes the best value into `models.toml` |
| `llmctl ask <model> "…"` | quick prompt that shows reasoning, answer and tok/s (replaces `scripts/ask.sh`) |
| later: `llmctl service install` | generate a systemd `--user` unit for autostart |

## Crates (following the conventions in github.com/sobrinth)

- **Workspace layout:** edition 2024, `resolver = "3"`, `crates/*`, `[workspace.dependencies]`, `rustfmt.toml` max_width 110, clippy denies `unwrap_used`/`expect_used`/`panic`, `strip = true`.
- **Config and errors:** `serde` + `toml` with `deny_unknown_fields` on all config types, and `thiserror` 2.
- **Async, logging, HTTP:** `tracing` + `tracing-subscriber` (env-filter), `tokio` (process, signal, macros, rt-multi-thread), and `reqwest` 0.12 with rustls and no default features.
- **CLI:** `clap` (derive). This is new compared to your repos, but a multi-subcommand CLI needs it. `argh` or `lexopt` would be lighter alternatives.
- **Downloads:** `hf-hub` 1.0 (async, Xet). Pitfall: it ignores `HF_TOKEN`/`HF_HOME`, so pass the token and target directory explicitly. Fallback: shell out to `hf download`.
- **Checksums:** `sha2`.

Proposed crates:

```
crates/
  llmctl/      bin: CLI, wiring
  config/      models.toml / harness.toml / lock types, inheritance, validation
  backend/     Backend trait + llama_cpp impl (build, render argv/INI, flag help parsing)
  hub/         HF resolve, download, verify
```

The `Backend` trait (`build`, `render_single`, `render_router`, `known_flags`, `health`) keeps a second engine possible without changing the config model. Each backend gets its own `args` table (`[models.x.args]` for llama.cpp, `[models.x.mistralrs]` later).

## Prior art: what we take, what we don't

| project | take | leave |
|---|---|---|
| **llama.cpp router / presets** | use it directly: lazy load, LRU unload, memory margin, idle sleep | hand-editing the INI |
| **llama-swap** (Go) | idea: one endpoint, models swapped on demand, TTL | dependency. The native router now covers this |
| **mistral.rs** | TOML where each key maps to a CLI flag and holds several models; multi-model routing and unload/reload; metric names; OpenAI/Anthropic request types in `mistralrs-server-core` as a reference | as an engine **for now**: CPU-offloaded MoE experts are broken or very slow on x86 (#2492, #2557, fixes unmerged), Qwen4-35B untested, IQ quants unsupported. Your fork (`d02f4f35`, a Windows-only build fix) is 267 commits behind and can be dropped |
| **aihub-core** (bbv) | capability schema (`max_input/output_tokens`, tools/vision/reasoning flags, sampling defaults, hosting location); long `/health` start timeouts; turning thinking off per request with fallback | everything else. It is a consumer platform (LiteLLM, vLLM, Compose). Being a clean backend for it later is just a matter of a well-behaved OpenAI endpoint |
| **ollama / LM Studio** | none | they hide the build and flags we want to control |

## Phases

0. **Done.** Bash scripts and `CHECKLIST.md`. Get Qwen4 running, find `n-cpu-moe`, tune sampling.
1. **Foundation.** Workspace, `config` crate (`models.toml`, lock, inheritance, validation), `llmctl check`, `llmctl build` with the lock. Port the bash profiles to `models.toml`.
2. **Run.** `pull` with sha256 verification, `serve` (single and router), `status`, `ask`. Delete the bash equivalents.
3. **Measure.** `bench` sweeps stored as JSONL with build id, plus `--apply`. Comparisons across llama.cpp updates show regressions.
4. **Serving improvements** (the "KV stores and fancy stuff"). All of these exist in llama-server today and just need config, measurement and docs:
   - `--cache-ram`: prompt cache in host RAM, which you have plenty of.
   - `--cache-reuse`: KV shifting to reuse chunks of earlier prompts.
   - `--ctx-checkpoints`: context checkpoints, which matter for hybrid/SWA models.
   - `--slot-save-path` + `POST /slots/:id?action=save|restore`: **KV cache persisted to disk**, e.g. a long system prompt or document precomputed once. Neither llama.cpp nor mistral.rs does this automatically. The harness could manage named, persisted prefixes.
   - Speculative decoding types such as `draft-mtp` and `ngram-*`, compared with `bench`.
   - `--sleep-idle-seconds` to free VRAM when idle; metrics to Prometheus/Grafana if wanted.
5. **Optional.** A second backend (mistral.rs, once its CPU-MoE fixes land), export to LiteLLM/aihub-core `model_info`, a systemd user service, serving to estera/LAN behind auth.

## Open questions

1. Tool name (`llmctl` is a placeholder).
2. Is `clap` OK, or do you want to stay dependency-light (`lexopt`)?
3. Router mode by default (one endpoint, models swapped on request; a swap costs a model reload) or single model by default?
4. Manual start only, or a systemd user service as well?
