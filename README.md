# kachelctl

A command-line tool that turns one Linux workstation with an NVIDIA GPU into a dependable local LLM host, built on
[llama.cpp](https://github.com/ggml-org/llama.cpp).

kachelctl does not run models itself. It handles everything around llama.cpp that otherwise ends up as shell scripts
and notes that decay: building a pinned llama.cpp, fetching verified model files, turning a model registry into the
right flags, supervising the server, keeping parallel agent requests inside the context, and measuring every change.

The repo also contains a complete, documented tuning of **Qwen4-35B-A3B** (36 GB in 4 bit) on a 16 GB GPU. The experts
live in RAM behind an MoE cache, with q8_0 KV and MTP drafting. It reaches 190–200 tok/s at 128k context, and ~130 tok/s
at 256k with two parallel agent slots. See [docs/tuning/qwen4.md](docs/tuning/qwen4.md).

> [!NOTE]
> **Status:** a personal tool, published as is. It is developed and tested on one machine: Ryzen 9 7950X3D,
> 128 GB RAM, RTX 5070 Ti 16 GB, Arch-based Linux. Expect to adapt paths and flags for yours. Linux + NVIDIA + systemd
> only.

> [!IMPORTANT]
> Developed and extended by humans and AI coding agents, largely running on the models kachelctl hosts itself.

## Features

### llama.cpp builds

- **Pinned builds.** `build` compiles the commit pinned in `kachel.lock`. It can also build from a release source
  archive (verified by sha256), for forks like Unsloth's that publish their merged source only as a release.
- **Updates only when you ask.** `--update` moves the pin to the newest commit or release; `--ref` and `--pr N` build
  a tag, commit or pull request. Each commit gets its own build directory, so a rollback is a `git checkout` of the
  lock and does not recompile.
- **Recorded toolchain.** The lock stores the effective cmake flags and the nvcc, CUDA, gcc, cmake and driver
  versions. `doctor` checks driver, nvcc and GPU, and whether the build sees the GPU.

### Models

- **Verified downloads.** `pull` downloads GGUF files from Hugging Face at a pinned revision, resumes interrupted
  downloads and checks the sha256. The lock records revision, size, hash and the hash of the chat template, so a
  re-upload with a changed template is reported, not silently picked up.
- **A TOML registry, no code.** `models.toml` has one entry per model or mode, with `inherits` chains and
  per-architecture defaults (`[families.<arch>]`, read from the GGUF). Args are llama.cpp's own long flags, layered
  from machine-wide to per-start (`--set key=value`). `serve --dry-run` prints the exact command.
- **Validated against your build.** `check` compares every arg with the flags the pinned llama.cpp build actually
  knows, checks files against the lock, and checks the context against what the model supports. llama.cpp renames
  flags often.
- **Context and split policy.** The context size comes from the entry's `capabilities.context`. A model with a pinned
  `n-cpu-moe` (experts in RAM) gets a fixed GPU/CPU split; otherwise llama.cpp's `--fit` decides it, keeping
  `fit_target_mib` of VRAM free for the desktop.
- **Reasoning-effort aliases.** Clients send OpenAI effort levels (`minimal`, `medium`, `max`), which some chat
  templates reject with HTTP 400. `effort_aliases` maps them to levels the template knows, through a small Jinja
  prelude kachelctl adds to the template at start.
- **Vision and community models.** `mmproj` adds image input. Community builds (abliterated models, for example)
  are marked `provenance = "community"`.
- **`inspect`** shows a model's or GGUF file's architecture, layers, experts, native context, chat template,
  recommended sampling and license.

### Serving

- **One port for everything.** `serve` runs llama-server with its web chat UI and an OpenAI- and Anthropic-compatible
  API on `127.0.0.1:8642`; the model name is the model id. `serve --router` offers every downloaded model and loads
  the one a request names (`models_max` at a time, least recently used unloaded first).
- **Foreground or background.** `serve` is a supervisor in the foreground: it reports when the model is ready
  (systemd `READY`), stops llama-server cleanly on Ctrl+C, and kills it after a grace period. `start` runs the same
  thing as a transient systemd user unit and returns once the model is loaded. A crash is restarted at most 3 times
  in 10 minutes. `stop`, `restart` (keeps the running model) and `logs [-f]` (the journal, colour-coded) go with it.
- **Context admission for parallel requests.** With several slots sharing one KV pool (`parallel = 2`,
  `kv-unified`), two long requests can together overflow it. llama-server then answers HTTP 500 and kills a slot.
  This happens, for example, when an agent harness sends a compaction request next to the running step. kachelctl's
  admission coordinator sits on the public port and counts each prompt exactly with llama-server's own token-count
  endpoints:
  - **Fits:** the request is forwarded.
  - **Does not fit right now:** it is held in arrival order until room frees.
  - **Held too long:** after `hold_secs` it gets a 429 with `Retry-After`.
  - **Never fits:** a prompt larger than the whole pool gets the API's native context-overflow error
    (OpenAI `context_length_exceeded`, Anthropic "prompt is too long"), so the client compacts instead of retrying.
  - **Generation too long:** `max_tokens` is clamped so a generation cannot run the pool full.

  If anything is uncertain, the request is forwarded unchanged. Everything else passes through as is, so clients need
  no changes ([ADR](docs/arc42/decisions/2026_12_17_kv_admission_coordinator.md)).
- **Idle sleep.** With `sleep-idle-seconds` (900 in the example), llama-server unloads the model after 15 minutes
  without requests (VRAM 13.5 GB → 0.3 GB) and reloads it on the next request (~7 s from the page cache). `status`
  and the coordinator read only endpoints that do not count as activity, so polling them never keeps the model awake
  or wakes it. `sleep` does it without waiting for the timer, in place: a router unloads through
  `POST /models/unload`, a single-model server through `POST /sleep`, a route the build adds from `sleep.patch`
  (`harness.toml [builds.X] patches`); the server stays up either way and the next request reloads the model
  ([ADR](docs/arc42/decisions/2026_12_20_sleep_now_via_build_patch.md)).
- **Saved contexts.** `slot save <name>` writes the processed context (KV cache, recurrent state, checkpoints) to
  disk, and `slot restore <name>` brings it back, also after a restart. A 13k-token document is back in <0.1 s
  instead of ~5 s. Restoring into a different model is refused.
- **Status at a glance.** `status` shows the model, context, slots, sleep state, speeds so far, MTP acceptance,
  prompt-cache hits, the coordinator's queue and pool usage, and VRAM. `ask` streams one prompt, with the thinking
  dimmed and speed and drafts at the end.
- **Usage stats.** `stats` shows what the server has served: the current session and all-time totals (prompt and
  generated tokens, cache and MoE-cache hits, requests) that accumulate across restarts — `serve` samples the
  counters every minute, so a restart or crash costs at most a minute of counting
  ([ADR](docs/arc42/decisions/2026_12_20_stats_all_time_totals.md)).
- **Local by default.** It binds to `127.0.0.1`. A non-local `host` requires `api_key_file` (keys stay outside the
  config), or the explicit opt-in `allow_unauthenticated = true` for a trusted LAN behind a firewall. Behind the
  coordinator, llama-server itself always stays on loopback. The example config allows only same-origin browser requests (`cors-origins`).

### Measuring

- **Speed on a real server.** `bench` starts the model as `serve` would (not llama-bench, which misses MTP and
  out-of-memory under load). It measures prose, code and edit generation, long-prompt processing, cache reuse, MTP
  acceptance, load time and VRAM.
- **Sweeps.** `--sweep key=v1,v2|a..b:step` tries any flag and combines several sweeps into a matrix. `--apply`
  writes the winner into `models.toml`, keeping your comments, but only if it is >3% faster and no workload is more
  than 5% slower.
- **Cache behaviour.** `bench --scenario cache` counts the tokens re-processed on a next turn, a regenerated answer,
  an edited message and a conversation switch.
- **Quality.** `quality --kld` measures the KL divergence against stored reference logits: the noise floor on the
  same build, or the drift after a build update. `quality --prompts` runs a prompt suite (reasoning with and
  without thinking, facts, code, JSON, German, tool calls) with automatic checks.
- **History.** Every result goes to `bench/<model>.jsonl` with the build commit, file hashes, resolved args and
  machine state (kernel, driver, CUDA, governor, power limit, …). It is compared with the last run on the same
  workload; `--history` lists the runs.

## Requirements

- Linux with systemd (for `start`/`stop`/`logs`; `serve` runs in the foreground without it)
- an NVIDIA GPU with driver and CUDA toolkit (`nvcc`), `cmake`, `git`, a C++ compiler nvcc supports
- a recent stable Rust toolchain (1.88 or newer) to build kachelctl
- disk and RAM for the models you want (the example models are ~36 GB each)

## Quick start

```sh
git clone https://github.com/sobrinth/kachelctl && cd kachelctl
cargo install --path crates/kachelctl            # into ~/.cargo/bin (again after every update)

mkdir -p ~/.config/kachelctl                     # your config lives here, not in the repo
cp examples/harness.toml examples/models.toml ~/.config/kachelctl/
$EDITOR ~/.config/kachelctl/harness.toml         # threads, CUDA architecture, cuda_home, host compiler

kachelctl doctor                                 # toolchain, driver, GPU, builds
kachelctl build --build unsloth                  # the llama.cpp build the example models use (writes kachel.lock)
kachelctl pull qwen4                             # download, verify, pin
kachelctl serve qwen4                            # chat UI + API on http://127.0.0.1:8642
```

The example `models.toml` is tuned for 16 GB of VRAM. On another GPU, start by sweeping the split:
`kachelctl bench qwen4 --sweep n-cpu-moe=,30..40:2 --sweep moe-cache-mib=2048,4096`.

The full walkthrough (prerequisites, first start, tuning, sampling, uncensored models, troubleshooting) is
[CHECKLIST.md](CHECKLIST.md).

## Configuration

kachelctl looks for `harness.toml` + `models.toml` in `--config-dir`, `$KACHEL_CONFIG_DIR`, the current directory and
its parents, then `~/.config/kachelctl`. That directory is your state. Keep it in git (for example in your dotfiles):

| file | written by | contents |
|---|---|---|
| `harness.toml` | you | this machine: models dir, host/port, coordinator, router, llama.cpp source and builds, machine-wide args |
| `models.toml` | you, `bench --apply` | the model registry: sources, files, capabilities, llama.cpp args, inheritance |
| `kachel.lock` | `build`, `pull` | pinned llama.cpp commits + toolchain, model file revisions + sha256 |
| `bench/<model>.jsonl` | `bench`, `quality` | measurement history with build, args and machine context |
| `prompts/` | optional | replaces the built-in benchmark workload |

Both TOML files start with `version = 1`, the config format. kachelctl knows which formats it reads and says so when a
file is newer than the binary. Any of these files may be a symlink (into a dotfiles repo, say); kachelctl writes
through it. `examples/` holds the reference machine's config as a starting point. Model files go to `models_dir`
(default `~/models`), builds to `~/.local/share/kachelctl/builds`, logs and runtime state to
`~/.local/state/kachelctl`.

## Commands

```sh
kachelctl doctor                                 # toolchain, driver, GPU, builds
kachelctl build [--update|--ref R|--pr N]        # llama.cpp at the pinned commit (or move the pin)
kachelctl pull [model...] [--update]             # download + verify + pin model files
kachelctl list | check | inspect <model|file.gguf>

kachelctl serve [model] [--set key=value] [--dry-run] [-- llama-server args]   # one model, foreground
kachelctl serve --router                         # all downloaded models, switched per request
kachelctl start [model|--router] [--set k=v]     # same, as a systemd user unit; returns when loaded
kachelctl stop | restart | logs [-f]
kachelctl sleep                                  # model asleep now: VRAM free, the next request reloads it
kachelctl run [model] [--set key=value] [-- llama-cli args]                    # chat in the terminal
kachelctl status                                 # server, model, speeds, MTP acceptance, admission, VRAM
kachelctl stats                                  # what it served: this session + all-time totals across restarts
kachelctl ask "prompt" [--think off] [--effort high] [--temp 0.5] [-m model]   # one prompt, streamed
kachelctl slot save|restore|list|rm <name>       # processed context to disk and back

kachelctl bench [model] [--sweep key=v1,v2|a..b:step]... [--apply] [--history] # speed on a real server
kachelctl bench [model] --scenario cache         # tokens re-processed: next turn, regenerate, edit, switch
kachelctl quality [model] [--kld|--prompts] [--set key=value] [--reference model]
```

`--set` overrides an arg for one start (`--set n-cpu-moe=` removes it). Shell completion, including model ids and
build names from your config: `COMPLETE=fish kachelctl | source` (likewise `bash`, `zsh`).

Agent harnesses (opencode, Claude Code, …): setup, limits and test results in [docs/agents.md](docs/agents.md).

## Repository layout

```
crates/kachelctl   the CLI: serve/supervise, admission coordinator, bench, quality, build, pull, …
crates/config      harness.toml / models.toml / kachel.lock types, inheritance, arg layering
crates/backend     llama.cpp backend: builds, argument rendering
crates/hub         Hugging Face downloads and verification
crates/gguf        GGUF metadata reader
examples/          the reference machine's harness.toml and models.toml
prompts/           the fixed benchmark and quality workloads (compiled into kachelctl)
scripts/           tuning experiments that drive kachelctl
docs/arc42/        architecture documentation and decisions (ADRs)
docs/tuning/       tuning results for the reference machine, with its bench history
```

## License

[MIT](LICENSE). Models you download keep their own licenses; check each model card.
