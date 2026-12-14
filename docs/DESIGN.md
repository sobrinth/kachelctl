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
                          ┌──────▼──────┐
                          │  kachelctl  │  (Rust CLI)
                          └─┬───┬───┬───┘
        build/pin ┌─────────┘   │   └────────────┐ pull/verify
                  ▼             ▼ render+spawn    ▼
       ~/.local/src/llama.cpp   llama-server      ~/models/<org>/<repo>/…
       (cmake, CUDA sm_120)     (web chat + API)  (hf-hub, sha256-checked)
                                or llama-cli
                                (terminal chat)
```

### Ways to use a model

All three use the same `models.toml` entry. The renderer drops flags that the target binary doesn't know, for example `metrics` for llama-cli.

| mode | command | what runs | for |
|---|---|---|---|
| **terminal chat** | `kachelctl run <model>` | `llama-cli` in the foreground, no server | quick local chat, testing a model or quant |
| **server** | `kachelctl serve [model]` | `llama-server`: **web chat UI** at `http://127.0.0.1:8642` **plus API** on the same port | everyday use, tools, agents |
| **terminal client** (later) | `kachelctl chat [model]` | a Rust REPL against a server that is already running | chat in the terminal without loading the model twice |

**API surface** (all provided by llama-server, checked against llama.cpp master on 2026-12-14):
- **OpenAI-compatible:** `/v1/chat/completions` (streaming, tool calls with `jinja`, `reasoning_content`), `/v1/responses`, `/v1/completions`, `/v1/models`, `/v1/embeddings`, `/v1/rerank`.
- **Anthropic-compatible:** `/v1/messages`.
- **Operational:** `/health`, `/metrics` (Prometheus), `/slots`.

Tools like Hermes, OpenWebUI, coding agents and editor plugins get base URL `http://127.0.0.1:8642/v1`, an API key (any value, unless `api_key` is set in `harness.toml`) and the model id from `models.toml`. kachelctl does not proxy the API. It only makes sure the right server with the right flags is running. Per-client snippets go in `docs/clients.md`.

### Built to become a systemd service later (no autostart for now)

`kachelctl serve` is designed so that a unit file is all that's needed later:
- **Runs in the foreground:** no daemonizing or PID files. Logs go to stdout/stderr through `tracing`, so journald picks them up as they are.
- **Clean shutdown:** stops on SIGTERM/SIGINT and passes the signal on to the llama-server child; if the child dies, it exits with a non-zero code.
- **Settings only from files** (`harness.toml`, `models.toml`) plus env overrides, with nothing interactive. The paths are absolute or derived from `$HOME`.
- **Ready signal:** sends `sd_notify(READY=1)` once `/health` answers (via the `sd-notify` crate, which does nothing outside systemd), so the unit can be `Type=notify` and dependent units wait until the model is actually loaded.
- **Later:** `kachelctl service install` writes `~/.config/systemd/user/kachelctl.service` (`ExecStart=kachelctl serve`, `Restart=on-failure`). It is the same command you run by hand today.

### The key decision: our TOML is the source of truth, llama.cpp's preset INI is generated

llama-server's router mode (`--models-preset file.ini`) uses one INI section per model, with keys that are llama-server flags. It also handles lazy loading, LRU unloading (`--models-max`, `--models-memory-margin`), idle sleep, and memory estimates. We want to use all of that, but the INI cannot be the source of truth:

- **Unknown keys are a hard error** (`common/preset.cpp`), so download sources, checksums and capabilities can't live in it.
- **It has no typing or inheritance** beyond the global `[*]` section.

So `models.toml` holds everything, and `kachelctl` **renders** it:

- **Router mode:** a generated `models.ini` in the state directory, plus `llama-server --models-preset …`.
- **Single-model mode:** an argv for one `llama-server -m …`, used for debugging, benchmarking and pinned setups.
- **Later:** a config for a second backend, LiteLLM/aihub-core `model_info` entries, and so on.

Launch flags stay as a **free-form map of llama-server long flag names**. They are not a Rust struct per flag, because llama.cpp renames flags often (the spec-decoding flags were renamed recently). Mistakes are caught by `kachelctl check`, which validates every key against `llama-server --help` of the *pinned* build. That way flag changes never need a code change, but are still caught before launch.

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
n-cpu-moe = 20                  # written by `kachelctl bench --apply`
temp = 1.0
top-p = 0.95
top-k = 20
reasoning = "on"

[models.qwen4-fast]             # variant: same files, different defaults
inherits = "qwen4"
args = { reasoning = "off", temp = 0.7, top-p = 0.8, presence-penalty = 1.5 }
```

- `inherits` gives variants without copy-paste. It is resolved by kachelctl before rendering.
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

`kachelctl pull` without `--update` fetches exactly what's locked and verifies the sha256, which the Hugging Face Hub exposes for every LFS file. `--update` moves to the newest revision and rewrites the lock. The same applies to `kachelctl build --update` for llama.cpp.

## Commands

| command | does |
|---|---|
| `kachelctl build [--update \| --ref <ref> \| --pr <n>]` | clone/checkout the locked commit, run cmake with the flags from `harness.toml`, record the commit and flags |
| `kachelctl pull [model…] [--update]` | download sources for the models (or all), verify sha256, update the lock |
| `kachelctl check` | validate config: unknown flags (against `llama-server --help`), missing files, capability/args consistency |
| `kachelctl serve [model]` | no model: router mode with all models. With a model: single model. Supervise the child, wait for `/health` with a long timeout, forward signals, keep logs |
| `kachelctl status` | server up?, loaded models (`/v1/models`), VRAM (nvidia-smi), slots (`/slots`), metrics |
| `kachelctl bench <model> [--sweep n-cpu-moe=8..28]` | run llama-bench, append results to `bench/<model>.jsonl` together with the build commit, `--apply` writes the best value into `models.toml` |
| `kachelctl run <model>` | terminal chat with llama-cli (same model entry, no server) |
| later: `kachelctl chat [model]` | terminal client against the running server |
| `kachelctl ask <model> "…"` | quick prompt that shows reasoning, answer and tok/s (replaces `scripts/ask.sh`) |
| later: `kachelctl service install` | write a systemd `--user` unit that runs `kachelctl serve` (not enabled automatically) |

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
  kachelctl/      bin: CLI, wiring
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
1. **Foundation.** Workspace, `config` crate (`models.toml`, lock, inheritance, validation), `kachelctl check`, `kachelctl build` with the lock. Port the bash profiles to `models.toml`.
2. **Run.** `pull` with sha256 verification, `run` (llama-cli), `serve` (single and router, systemd-ready), `status`, `ask`. Delete the bash equivalents.
3. **Measure.** `bench` sweeps stored as JSONL with build id, plus `--apply`. Comparisons across llama.cpp updates show regressions.
4. **Serving improvements** (the "KV stores and fancy stuff"). All of these exist in llama-server today and just need config, measurement and docs:
   - `--cache-ram`: prompt cache in host RAM, which you have plenty of.
   - `--cache-reuse`: KV shifting to reuse chunks of earlier prompts.
   - `--ctx-checkpoints`: context checkpoints, which matter for hybrid/SWA models.
   - `--slot-save-path` + `POST /slots/:id?action=save|restore`: **KV cache persisted to disk**, e.g. a long system prompt or document precomputed once. Neither llama.cpp nor mistral.rs does this automatically. The harness could manage named, persisted prefixes.
   - Speculative decoding types such as `draft-mtp` and `ngram-*`, compared with `bench`.
   - `--sleep-idle-seconds` to free VRAM when idle; metrics to Prometheus/Grafana if wanted.
5. **Optional.** A second backend (mistral.rs, once its CPU-MoE fixes land), export to LiteLLM/aihub-core `model_info`, a systemd user service, serving to estera/LAN behind auth.

## Decisions

- **Name:** `kachelctl`.
- **Usage modes:** `run` (terminal chat via llama-cli) and `serve` (web chat UI plus OpenAI- and Anthropic-compatible API on one port). The terminal client `chat` comes later.
- **API:** whatever llama-server provides, with no proxy of our own. The target clients are Hermes and other OpenAI-compatible tools.
- **Port:** default `8642`, set once in `harness.toml` (`port`), and every mode, client snippet and the later systemd unit takes it from there. Deliberately not 8080 (llama.cpp, llama-swap and many dev servers use it) and not other LLM tool defaults (Ollama 11434, LM Studio 1234, LiteLLM 4000, Gradio 7860, koboldcpp 5001).
- **Start:** manual only for now. `serve` is built to be systemd-ready (foreground, signals, journald logs, `sd_notify`), and the unit file comes later.

## Open questions

1. Is `clap` OK, or do you want to stay dependency-light (`lexopt`)?
2. Router mode by default for `serve` (one endpoint, models swapped on request; a swap costs a model reload) or single model by default?
