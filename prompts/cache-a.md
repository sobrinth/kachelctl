# Local Qwen4 with llama.cpp: checklist

**Machine:** Ryzen 9 7950X3D (16C/32T, AVX-512) · 128 GB RAM · RTX 5070 Ti 16 GB (Blackwell, sm_120) · CachyOS · NVIDIA driver 620.

**Model:** Qwen4-35B-A3B, released 2026-12-04 under Apache-2.0. It is a mixture-of-experts (MoE) model: 35B parameters in total, but only about 3B are active per token. It is a hybrid thinking model (thinking can be switched on and off), has a context window of up to 1M tokens, and adds a 20B "n-gram/engram" embedding table and a multi-token-prediction (MTP) head.

**Why llama.cpp:** in the 4-bit Unsloth quant (`UD-Q4_K_XL`) the model is 36 GB, which does not fit in 16 GB of VRAM. llama.cpp can split each layer: attention and the shared expert run on the GPU, some of the routed experts sit in RAM and run on the CPU, and the 11.5 GB n-gram table is memory-mapped from disk. Because only about 3B parameters are active per token, the CPU share stays fast enough. vLLM and other GPU-only servers would need the whole model in VRAM.

```
local-llm/
├── CHECKLIST.md          ← this file
├── config.sh             ← paths (~/models, llama.cpp from `kachelctl bin`), host/port/API key
├── serve.sh              ← START THE SERVER:  ./serve.sh [profile] [extra llama-server args]
├── profiles/*.conf       ← one file per model/mode (model path, context, split, sampling, thinking)
└── scripts/
    ├── download.sh       ← fetch GGUFs into ~/models/<org>/<repo>/
    ├── bench.sh          ← find the best GPU/CPU split (llama-bench sweep)
    └── ask.sh            ← one-shot prompt with timing, for A/B-testing settings
```

---

## 1. Install prerequisites (one time)

- [ ] Install the CUDA toolkit (only the driver is installed today, so `nvcc` is missing):
  ```fish
  sudo pacman -S cuda
  ```
  It installs to `/opt/cuda`. `kachelctl build` puts it first in `PATH` and passes the host compiler from `harness.toml` (`host_compiler`, the `NVCC_CCBIN` of the cuda package), so you don't need to change your shell config.
- [ ] Install kachelctl (Rust toolchain needed) and make it find its config from anywhere:
  ```fish
  cargo install --path crates/kachelctl
  ln -s ~/Projects/local-llm ~/.config/kachelctl
  ```
- [ ] Already present: `git`, `cmake`, `gcc`, `jq`, `uv`. `uv` runs the Hugging Face `hf` CLI on demand, so there's nothing else to install.
- [ ] Optional: `sudo pacman -S nvtop` to watch VRAM and GPU load while tuning.

> Don't use the repo `llama-cpp` package: it is CPU-only. The AUR `llama.cpp-cuda-git` works, but building it yourself lets you pin a version and test pull requests, which matters for a model that is only days old.

## 2. Build llama.cpp

- [ ] `kachelctl build`
  - Clones to `~/.local/src/llama.cpp` if needed and builds the commit pinned in `kachel.lock` into `~/.local/share/kachelctl/builds/<name>-<commit>/bin`, with the cmake flags from `harness.toml`: `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120` (the RTX 50xx architecture), `GGML_NATIVE=ON` (Zen 4 / AVX-512, which matters for the experts that run on the CPU).
- [ ] Check: `kachelctl doctor` (driver, nvcc, GPU, build commit, the build sees the 5070 Ti).
- Updating later: `kachelctl build --update` (newest master), `--ref b12345` (a tag or commit), `--pr <number>` (a pull request). The lock records the commit; roll back with `git checkout kachel.lock && kachelctl build` (old builds are reused, not recompiled). The scripts use whatever the lock pins (`kachelctl bin`).

## 3. Download the model into ~/models

- [ ] `scripts/download.sh qwen4`: Unsloth `UD-Q4_K_XL`, 36.2 GB in two parts. Part 2 (11.5 GB) is the n-gram table.
  The download resumes if interrupted; just run it again. Files go to `~/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/`.
- Other presets (`scripts/download.sh --help`):

  | preset | size | when |
  |---|---|---|
  | `qwen4` | 36.2 GB | **default**: best balance |
  | `qwen4-q6` | 52.2 GB | best quality; more experts in RAM, so slower |
  | `qwen4-q3` | 30.9 GB | more of the model fits on the GPU, so faster; slight quality loss |
  | `qwen4-vision` | 0.9 GB | adds image input (`./serve.sh qwen4-vision`) |
  | `qwen4-abliterated(-ud)` | ~36 GB | uncensored, see section 6 |

- Any other GGUF: `scripts/download.sh <org/repo> '<glob>'`, then add a profile (section 7).

## 4. First start

- [ ] `./serve.sh` (profile `qwen4`, thinking on, 64k context, automatic GPU/CPU split with `--fit on`)
- [ ] Wait for `server is listening on http://127.0.0.1:8642`. The first load reads 36 GB from disk; later loads come from the page cache.
- [ ] Open **http://127.0.0.1:8642**, the built-in chat UI. Thinking is shown in a collapsible block.
- [ ] Quick test from a second terminal: `scripts/ask.sh "Write a haiku about VRAM"`. It prints the thinking, the answer and tokens per second.
- [ ] Watch `nvidia-smi` (or `nvtop`): VRAM should be close to full, but not swapping.
- API for other tools: OpenAI-compatible at `http://127.0.0.1:8642/v1`, model name = the profile's `ALIAS`, any API key.
- Stop: `Ctrl+C`. Show the command without running it: `DRY_RUN=1 ./serve.sh`.

## 5. Tune for speed (do once per model/quant)

**Automated:** `scripts/autotune.sh` runs all of the steps below unattended (about 1–2 h, `--quick` about 40 min). Stop the server and close the browser first. It writes `docs/tuning/qwen4/<date>/summary.md` with tables, the winners and suggested profile lines. It never changes the profile itself. The manual steps below are for understanding the results or trying something specific.

Speed depends mostly on how many expert layers fit on the GPU. By default `--fit` works this out at every start, keeping `FIT_TARGET` MiB (1536, set in `config.sh`) free for the desktop. That's a good baseline. Only replace it if a measurement is clearly better.

- [ ] Optional, **before the first download**: `~/models` is on btrfs with zstd compression. GGUFs barely compress, and the n-gram table is read in small random pieces, so turn compression off for that folder (checksums stay on):
  ```fish
  btrfs property set ~/models compression none
  ```
- [ ] Close VRAM-heavy apps (browser hardware acceleration and games count). The desktop already uses about 1.3 GB.
- [ ] Baseline: `./serve.sh`, then `scripts/ask.sh "..."` with a fixed prompt. Note tok/s, and the split `--fit` chose in the server log.
- [ ] `scripts/bench.sh`: tries `--n-cpu-moe` = 8…28, i.e. how many of the 40 layers keep their experts in RAM. Runs where too much is on the GPU fail with out-of-memory errors; that's expected. In the table, **tg** is generation speed and **pp** is how fast the prompt is read.
  Only if a fixed value is clearly faster than the `--fit` baseline, put it in `profiles/qwen4.conf` (`N_CPU_MOE=20`, example). This turns off the automatic split, so leave yourself headroom for the context.
- [ ] Prompt speed (most noticeable with long inputs and agents): `UBATCH_SWEEP="512,2048,4096" scripts/bench.sh`. Larger batches send the CPU-held experts' weights to the GPU once per batch.
  Put the winner in the profile: `UBATCH=2048 BATCH=4096`.
- [ ] Try these one at a time, measuring with `scripts/ask.sh` (same prompt each time, look at tok/s):
  - `MTP=1`: the model drafts 2 tokens ahead using its built-in head. The output shows the accepted/drafted ratio. With experts on the CPU, checking the drafts costs more, so keep it only if tok/s goes up. Use it only with `--fit`, which accounts for its memory.
  - `THREADS`: compare with `THREADS_SWEEP="8,16" scripts/bench.sh`. The V-cache CCD is CPUs 0–7 (plus their SMT siblings 16–23). For pinning, add `EXTRA_ARGS=(-C 0xFF --cpu-strict 1)` with `THREADS=8`.
  - `LAZY_MODE=off`: keeps the 11.5 GB n-gram table in RAM instead of reading it on demand. You have the RAM.
  - `KV_TYPE=q8_0`: Qwen4 is a hybrid model, and only its attention layers have a KV cache, so the saving is small. Mostly useful for very long contexts.
- [ ] Context size: `CTX=65536` is the default. Raise it to `131072`/`262144` when needed (long documents, coding agents). With `--fit`, the split adjusts automatically. Memory estimate without starting: `~/.local/src/llama.cpp/build/bin/llama-fit-params -m <model> -c 131072`.
- Optional (root): `sudo nvidia-smi -pm 1` (persistence mode) makes the GPU initialise faster at startup.

## 6. Uncensored models (optional)

Qwen4 comes with safety tuning. **Abliterated** models are community builds in which the "refusal direction" has been removed from the weights. They answer instead of refusing, with mostly the same intelligence (usually a little lower in benchmarks). They are not from Qwen, have no shared provenance, and can be more prone to errors. Use them for your own use and stay within the law.

- [ ] `scripts/download.sh qwen4-abliterated`: **huihui-ai**'s abliteration (the best-known author of abliterated models), GGUF by prithivMLmods, `Q4_K_M` as a single 36 GB file.
  Start with `./serve.sh qwen4-abliterated`.
- [ ] Alternative: `scripts/download.sh qwen4-abliterated-ud`, an abliterated Unsloth UD-Q4_K_M (Qwara), also split into GGUF + n-gram table, with a separate MTP file in the repo. Start with `./serve.sh qwen4-abliterated-ud`.
- [ ] Run `scripts/bench.sh qwen4-abliterated` again, because the split can differ slightly between builds.
- Other abliterated Qwen4 GGUFs on Hugging Face: orcarouter, satellitedown ("Heretic"), dmognie ("OBLITERATED"), Tvene88, Abiray. Search HF for `Qwen4-35B-A3B abliterated GGUF`. Before downloading, check that the repo comes from a known uploader and lists SHA-256 hashes.
- Often you don't need an abliterated model: with the normal model, a clear system prompt that sets the role/fiction (via `SYSTEM=` in `ask.sh`, or in the web UI settings) is enough for most creative and technical requests.

## 7. Add another model

1. `scripts/download.sh <org/repo> '<glob>'`
2. `cp profiles/qwen4.conf profiles/<name>.conf` and set `MODEL` (for split files, the `-00001-of-0000N` file), `ALIAS`, `CTX` and the sampling values from the model card.
   For a model that is not Qwen4, set `PLE_CPU=0` (the n-gram table flags only apply to Qwen4).
3. `scripts/bench.sh <name>`, then put `N_CPU_MOE` in the profile. For a dense (non-MoE) model, use `EXTRA_ARGS=(-ngl 40)` instead.
4. `./serve.sh <name>`

## 8. Tune the output (quality and style)

Server defaults come from the profile. **Clients can override them per request**: the web UI has its own sampling settings (⚙), and so do OpenWebUI, IDE plugins and others. If you change a profile and nothing happens, check the client first.

| setting | thinking (`qwen4`) | no thinking (`qwen4-fast`) | effect |
|---|---|---|---|
| `TEMP` | 1.0 | 0.7 | randomness. Lower (0.3–0.6) for code, facts and extraction; higher for creative writing |
| `TOP_P` | 0.95 | 0.8 | only sample from the most likely tokens that together make up this probability |
| `TOP_K` | 20 | 20 | at most this many candidate tokens |
| `MIN_P` | 0.0 | 0.0 | drop tokens below this fraction of the top token's probability. 0.01–0.05 helps reduce nonsense at high temperatures |
| `PRESENCE_PENALTY` | 0.0 | 1.5 | discourages repeating topics/words. Raise to 0.5–1.5 if the model loops; too high makes the language strange |
| `REPEAT_PENALTY` | 1.0 | 1.0 | keep at 1.0 for Qwen (it hurts code) |

These are the values recommended by Unsloth/Qwen. Change one value at a time.

**Thinking:**
- [ ] `REASONING=on/off`: profile `qwen4` thinks first (better for maths, code and planning); `qwen4-fast` answers immediately.
  Per request: `THINK=0 scripts/ask.sh "..."` (API: `"chat_template_kwargs": {"enable_thinking": false}`).
- [ ] `REASONING_EFFORT=low|high|xhigh`: how much it thinks (`high` is the model's default).
- [ ] `REASONING_BUDGET=2048`: a hard limit on thinking tokens, if it thinks for too long on simple questions.

**Workflow for tuning:**
- [ ] Gather 3–5 prompts that are typical for you (code question, writing, factual question, a long document).
- [ ] Run each with `scripts/ask.sh` under different settings, e.g. `TEMP=0.5 scripts/ask.sh "..."`. Per-request settings don't need a restart.
- [ ] Put whatever you liked into a profile. Copying a profile for each use is fine: `qwen4-code.conf` (TEMP 0.6, thinking on), `qwen4-writer.conf` (TEMP 1.0, MIN_P 0.03, PRESENCE 0.5).
- [ ] Style and persona belong in the **system prompt** (web UI ⚙ → System Message, or `SYSTEM=` / the API), not in sampling settings. Examples: "Answer in German", "Be concise, no preamble", "Format code only as diffs".
- Signs of a problem:
  - Endless repetition: raise `PRESENCE_PENALTY` or lower `TEMP`.
  - Answers that wander or go off-topic: lower `TEMP`, set `MIN_P` to 0.02.
  - Very long thinking: set a `REASONING_BUDGET` or `REASONING_EFFORT=low`.
  - Cut-off answers: the client's `max_tokens` is too small, or `CTX` is full.

## 9. Troubleshooting

- **`unknown model architecture: qwen4exp`**: llama.cpp is too old. Run `kachelctl build --update`.
- **CUDA out of memory at startup**: raise `N_CPU_MOE` by 2, or lower `CTX`, or set `KV_TYPE=q8_0`.
- **Very slow (< 5 tok/s)**: check that `nvidia-smi` shows the process. Check that the build log says `CUDA` (if not, `nvcc` was missing). Check that RAM isn't swapping.
- **nvcc complains about the gcc version** (`unsupported GNU version`; system gcc is 16): `sudo pacman -S gcc14`, set `host_compiler = "/usr/bin/g++-14"` in `harness.toml`, then `kachelctl build --force`.
- **A flag is rejected after an update**: llama.cpp renames flags from time to time. Check `llama-server --help` and adjust `serve.sh`.
- **Reach it from other devices**: `HOST=0.0.0.0 API_KEY=something ./serve.sh`. Don't expose it without an API key.
# Introduction and goals

## Requirements overview

kachelctl is a small command-line tool that turns one workstation into a dependable local LLM host. It **does not run
models itself**. It builds and pins [llama.cpp](https://github.com/ggml-org/llama.cpp), downloads and verifies model
files, starts llama.cpp's binaries with the right flags for each model, and measures how well they run.

What a user can do with it:

- **Chat in the terminal** with a model (`kachelctl run <model>`, using llama-cli).
- **Serve a model** with a web chat UI and an OpenAI/Anthropic-compatible API on one port (`kachelctl serve`, using
  llama-server). Clients include the browser, Hermes, coding agents, OpenWebUI and editor plugins.
- **Add a model** by writing a config entry (no code), then fetch it reproducibly (`kachelctl pull`).
- **Update** llama.cpp or a model on purpose, see what changed, and roll back.
- **Tune** the GPU/CPU split, batch sizes, context and sampling with recorded benchmarks instead of guessing.

### The problem

Running current open-weight models locally is mostly configuration work, and that configuration decays:

- **The engine changes fast.** llama.cpp ships several builds a day and renames flags (the speculative-decoding flags
  were renamed during 2026). New model architectures need a current build, sometimes an unmerged pull request.
- **Models are too big for the GPU.** A 35B MoE model in 4-bit (36 GB) has to be split across a 16 GB GPU, system RAM
  and disk. The right split depends on the model, the quant, the context size and the free VRAM.
- **Model files change.** Hugging Face repos are re-uploaded (template fixes, new quants) without new names.
- **Knowledge is scattered** across model cards, issues and forum posts, and gets lost once a working setup exists.

Bash scripts (phase 0, the repo root) solve this for one model, but do not scale to many models, updates or
verification.

## Quality goals

| Priority | Goal | Meaning |
|---|---|---|
| 1 | **Reproducibility** | The same repo state produces the same llama.cpp build, the same model bytes and the same launch flags. |
| 2 | **Stability** | Nothing changes unless the user asks: no auto-update, no hidden state, no "last used settings". |
| 3 | **Extensibility** | New models, variants, llama.cpp builds and (later) engines are added through configuration. Qwen4 is just the first entry. |
| 4 | **Transparency** | Every launch shows the exact command. Every number comes from a recorded measurement. |
| 5 | **Operability** | Runs by hand today; later runs as a systemd user service without redesign. |

## Stakeholders

| Who | Expectation |
|---|---|
| Owner/operator (single user) | A setup that keeps working, is easy to extend, and is written in Rust in the owner's usual style. |
| API clients (Hermes, coding agents, OpenWebUI, editor plugins, later possibly aihub-core via LiteLLM) | A stable OpenAI-compatible endpoint: fixed port, stable model ids, `/health`, `/v1/models`, tool calls, `reasoning_content`. |
| Future self | Decisions and their reasons written down (this documentation). |
# Architecture constraints

## Hardware and OS

| Item | Value | Consequence |
|---|---|---|
| GPU | NVIDIA RTX 5070 Ti, 16 GB, Blackwell (sm_120) | Needs CUDA ≥ 12.8 and `CMAKE_CUDA_ARCHITECTURES=120`. Most current models must be split between GPU and CPU. |
| CPU | AMD Ryzen 9 7950X3D, 16C/32T, Zen 4, AVX-512, two CCDs (CPUs 0–7 + 16–23 have the 3D V-cache) | CPU-side MoE experts benefit from `GGML_NATIVE` and possibly thread pinning. |
| RAM | 128 GB DDR5 | Whole models fit in the page cache. Large MoE models are viable. |
| Disk | NVMe, LUKS, btrfs (`compress=zstd:1` on `/home`) | `~/models` has compression switched off. |
| OS | CachyOS (Arch), rolling, fish login shell | Toolchain (gcc, CUDA) moves. The build must record the versions it used. |
| Desktop | The GPU also drives the desktop (~1.3 GB VRAM, varies) | Free VRAM is not constant, so keep headroom (`--fit-target`). |

## Technical constraints

- **llama.cpp is the inference engine** ([ADR](../decisions/2026_12_14_llama_cpp_as_inference_engine.md)). Its CLI is
  the integration surface, and it is not stable.
- **Rust** for the harness, following the owner's conventions: edition 2024 workspace, `resolver = "3"`,
  `[workspace.dependencies]`, serde + toml with `deny_unknown_fields`, thiserror, tracing, tokio, reqwest with rustls,
  rustfmt max_width 110, clippy denying `unwrap_used`/`expect_used`/`panic`.
- **No root at runtime.** sudo needs a password, so installing CUDA and system tuning are documented manual steps.
- **Models are stored in `~/models`.**
- **Everything that defines the setup lives in this git repo.** Model weights and build output never do.

## Conventions

- Model ids (`qwen4`, …) are lowercase-kebab and identical everywhere: config, API `model` field, CLI.
- Flags in config use llama.cpp **long** names without dashes (`ctx-size`, not `c`).
- The default port is **8642** ([ADR](../decisions/2026_12_14_default_port_8642.md)).
# Context and scope

## Business context

```
   user (terminal)                       API clients
        │  kachelctl …                   (browser chat UI, Hermes, coding agents,
        ▼                                 OpenWebUI, editor plugins, LiteLLM)
 ┌─────────────┐   spawns/supervises            │ HTTP :8642
 │  kachelctl  │──────────────────────▶  llama-server  ◀──┘
 │             │──────────────────────▶  llama-cli (terminal chat, foreground)
 │             │──────────────────────▶  llama-bench / llama-fit-params / llama-perplexity
 └──┬───────┬──┘
    │       │ HTTPS (hf API, file download)
    │       ▼
    │   Hugging Face Hub
    │ git/cmake/nvcc
    ▼
 github.com/ggml-org/llama.cpp
```

| Partner | Interface | Direction |
|---|---|---|
| User | CLI (`kachelctl <command>`), config files in the repo | in |
| API clients | llama-server HTTP on `127.0.0.1:8642`: OpenAI `/v1/*`, Anthropic `/v1/messages`, web UI `/` | they talk to **llama-server directly**, not through kachelctl |
| llama.cpp upstream | git (clone/fetch), CMake build | out |
| Hugging Face Hub | REST API (revisions, file list, LFS sha256), file download (Xet/HTTP) | out |
| NVIDIA driver | `nvidia-smi` / NVML for VRAM and device checks | out |
| systemd (later) | `sd_notify`, journald, user units | both |

## Scope

**In scope:** building llama.cpp, the model registry, downloads and verification, rendering launch commands,
supervising llama-server, terminal chat via llama-cli, status, benchmarks and quality checks, diagnostics
(`doctor`), systemd readiness.

**Out of scope:**
- Inference itself.
- An API proxy or gateway. The router mode of llama-server covers multi-model routing.
- Authentication beyond llama-server's `--api-key`.
- Multi-host or multi-GPU scheduling.
- A GUI (llama-server's web UI is the GUI).
- Model discovery or search.
- Containers and Nix.
# Solution strategy and roadmap

## Strategy

| Quality goal | Approach |
|---|---|
| Reproducibility | A **lock file** pins the llama.cpp commit, build flags and toolchain, and the HF revision and sha256 of every model file ([ADR](../decisions/2026_12_14_lock_file_for_builds_and_models.md)). |
| Stability | Updates only via explicit `--update`. No hidden state: everything is derived from files in the repo. The GPU/CPU split is either computed by `--fit` with a fixed context, or pinned ([ADR](../decisions/2026_12_14_fit_policy.md)). |
| Extensibility | **Configuration, not code:** a typed `models.toml` holds sources and capabilities, plus a **free-form map of llama.cpp flags** rendered to argv or router INI ([ADR](../decisions/2026_12_14_toml_registry_rendered_to_llama_args.md)). Variants inherit from each other. Several llama.cpp builds can live side by side. |
| Transparency | Every launch logs its full command. `check` validates flags against the pinned build. Benchmarks are stored with their full context. |
| Operability | `serve` is a foreground supervisor, systemd-ready from day one ([ADR](../decisions/2026_12_14_systemd_ready_foreground_supervisor.md)). |

Core idea: **kachelctl is the layer upstream does not have.** llama.cpp now ships a router, a unified `llama` binary
with `serve`/`bench`/`fit-params`/`service`, and HF downloads. kachelctl does not duplicate these. It adds what they
lack: a typed, versioned registry; pinning and verification; side-by-side builds; benchmark history; and validation
([ADR](../decisions/2026_12_14_thin_orchestrator_no_bindings_no_proxy.md)).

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
| 4 | Serving features: `--cache-ram` size, context checkpoints, speculative decoding (`draft-mtp`, `ngram-*`), slot save/restore (KV to disk), `--sleep-idle-seconds`, metrics | measured gains are documented per model |
| 5 | `service install` (user unit), `import`, `du`/`gc`, cgroup containment, client snippets, optional second engine | as needed |

`serve` was moved ahead of the lock and `build` (phase 1a) so that daily use moves to kachelctl early. Since
phase 1b the bash scripts took their binaries from `kachelctl bin`; phase 2 removed the serving scripts and phase 3
the tuning scripts, so the repository has no bash left.
# Building block view

## Level 1: repository and files

```
local-llm/                      (git; backed up via remote, see chapter 7)
├── harness.toml                machine settings: paths, port, CUDA arch, threads, fit target, builds
├── models.toml                 model registry: sources, files, capabilities, flags, variants
├── kachel.lock                 generated: llama.cpp commits + toolchain, HF revisions + sha256
├── bench/<model>.jsonl         benchmark history (with build id and machine context)
├── templates/                  optional chat-template overrides (.jinja), referenced from models.toml
├── crates/                     the Rust workspace (below)
├── docs/arc42/                 this documentation
├── prompts/                    fixed workloads: speed prompts, long.md (frozen), the quality prompt suite
└── CHECKLIST.md                setup and usage walkthrough

~/.local/share/kachelctl/builds/<name>-<commit>/   llama.cpp build per commit (bin/, build-info.toml)
~/.local/share/kachelctl/builds/.work/<name>/      worktree + cmake tree per build name (incremental)
~/.local/src/llama.cpp/                            llama.cpp git checkout (shared)
~/models/<org>/<repo>/…                            model files, flat (ADR model store)
~/.local/state/kachelctl/                          generated router INI, logs, run state
```

## Level 2: crates

```
crates/
  kachelctl/   bin: clap CLI, command wiring, output (human + --json)
  config/      types for harness.toml / models.toml / kachel.lock; inheritance; validation
  backend/     Backend trait; llama_cpp implementation
  hub/         Hugging Face: resolve revision, list files + sha256, download, verify
  gguf/        minimal GGUF header reader (metadata only)
```

| Block | Responsibility | Notes |
|---|---|---|
| `kachelctl` | Parse commands, load config, call the other crates, print results | Every command has a `--json` output. |
| `config` | Parse with `deny_unknown_fields`, resolve `inherits` and architecture defaults, check capabilities against args, read/write the lock | Pure: no I/O besides reading and writing files. Fully unit-testable. |
| `backend` | `trait Backend { build, known_flags, render_single, render_router, health }`. The `llama_cpp` impl knows cmake, the binaries, the INI format and the flags from `--help` | A second engine is a second impl. A "generic" backend (command template with `{model}`/`{port}`) is a cheap option for experiments. |
| `hub` | HF API (`/api/models/<repo>/revision/<rev>`, tree with LFS sha256), downloads with resume, sha256 verification | Uses the `hf-hub` crate, with token and cache dir passed explicitly (it ignores `HF_TOKEN`/`HF_HOME`). Falls back to the `hf` CLI. |
| `gguf` | Read architecture, layer/expert counts, native context, chat template, `general.sampling.*` defaults | About 1k LOC, like most orchestrators; header only. |

## Commands

| Command | Purpose | Phase |
|---|---|---|
| `build [--build <name>] [--update \| --ref <r> \| --pr <n>]` | Build llama.cpp at the locked commit into its own dir; record commit, cmake flags, nvcc/gcc/driver | 1 |
| `check` | Validate config: unknown flags for the pinned build, missing files, capability/args consistency, lock drift | 1 |
| `doctor` | Driver/CUDA/nvcc, sm_120 in the build, `--list-devices`, binary vs lock, free VRAM; findings with stable ids | 1 |
| `pull [model…] [--update]` | Download locked files and verify sha256; `--update` moves to the newest revision | 2 |
| `inspect <model\|file>` | GGUF metadata, sizes, recommended sampling (from GGUF or model card) | 2 |
| `plan <model>` | `llama-fit-params` for the model's args: the split and memory `--fit` would choose (not built: `bench --sweep` answers the practical question) | later |
| `run <model>` | Terminal chat via llama-cli (same model entry) | 2 |
| `serve [model] [--router]` | Start llama-server on :8642, single model by default; supervise; print the command | 2 |
| `status` | Up/down, loaded models, `/slots`, `/metrics`, VRAM (NVML) | 2 |
| `ask "…" [-m model]` | One prompt to the running server: thinking, answer, tok/s, MTP acceptance | 2 |
| completions | `COMPLETE=fish kachelctl \| source` (clap_complete dynamic: model ids, builds) | 2 |
| `bench <model> [--sweep k=v,…] [--apply]` | Speed on a real llama-server per variant (ADR), stored to `bench/*.jsonl` with full context | 3 |
| `quality <model>` | KL divergence against stored reference logits via llama-perplexity (control + `--set` variant, `--reference` model); prompt suite | 3 |
| `service install` | Write `~/.config/systemd/user/kachelctl.service` (not enabled) | 5 |
| `import <file>`, `du`, `gc` | Adopt existing GGUFs into the lock; disk usage; delete files no lock entry references | 5 |
| later: `chat [model]` | Terminal REPL against the running server | 5 |
# Runtime view

## `kachelctl serve qwen4` (single model, the default)

1. Load `harness.toml`, `models.toml` and `kachel.lock`. Resolve `qwen4`: architecture defaults, then `inherits`
   chain, then the entry itself, then `--set` overrides, then the policies (context, split).
2. Check that the build named by the model (default `stable`) exists at the locked commit, and that all files exist
   with the locked size. A cheap check on every start: size and mtime against a verified-hash cache. A full sha256
   is computed only at `pull`/`verify`.
3. Render the argv for llama-server, dropping flags that the binary does not know, with a warning. Log the full
   command.
4. Spawn llama-server as a child in its own process group (tokio `process_group` + `nix::killpg`), with stdout/stderr
   inherited.
5. Poll `GET /health` until 200, with a long timeout (minutes: a cold 36 GB load). Log the split that `--fit` chose
   (from the server log) and the VRAM used.
6. Send `sd_notify(READY=1)`. Outside systemd this does nothing.
7. Wait. SIGINT/SIGTERM is forwarded to the child, with a grace period, then SIGKILL. If the child exits, kachelctl
   exits with the child's code.

## `kachelctl serve --router`

Like the above, except that step 3 renders all downloaded models (or `[router] models`) into a router preset INI
(`~/.local/state/kachelctl/models.ini`) and starts `llama-server --models-preset … --models-max N`:

- Each section is complete: exactly the args `serve <id>` would use. There is no `[*]` section, because kachelctl
  already did the layering, and a shared section would add a second precedence system to reason about.
- Models whose build differs from the default model's are left out (the router spawns children with its own binary).
  Args the build does not know are left out of the preset with a warning: llama-server aborts on unknown keys.
- The default model gets `load-on-startup`. The router reports healthy at once, while that model is still loading
  (`kachelctl status` shows `loading`).

llama-server then:

- starts one child llama-server per model on an internal port when a request names that model (`"model": "qwen4"`);
- unloads least recently used idle models when `--models-max` or `--models-memory-margin` require it;
- treats `qwen4` and `qwen4-fast` as **different processes**. Switching between them is a full reload, so variants
  that differ only in sampling or thinking are better used as per-request parameters
  (`chat_template_kwargs.enable_thinking`, `reasoning_effort`, `temperature`).

## `kachelctl run [model] [--set k=v] [-- llama-cli args]`

The same preparation as `serve` (shared `launch` module), rendered for llama-cli. Server-only args (`metrics`,
`cors-origins`, …) are dropped quietly; args neither binary knows produce a warning. A warning if another llama
process holds VRAM. kachelctl then `exec`s llama-cli, so the terminal and the exit code belong to it.

## `kachelctl status`

`GET /health` (up / loading / down, exit 3 when down), `/props` (model, context, build; the model path is compared
with `kachel.lock`), `/models` (router: per-model state), `/slots` (busy), `/metrics` (tokens served, prompt and
generation tok/s, MTP draft acceptance), and VRAM per GPU with the llama processes from NVML.

## `kachelctl ask "prompt"`

One streamed `POST /v1/chat/completions`. Reasoning deltas are shown dimmed on a terminal; with stdout piped, only
the answer goes to stdout and thinking plus statistics go to stderr. The final chunk's `timings` give prompt and
generation speed, cached tokens and MTP drafts accepted. Per-request overrides map to the API: sampling fields,
`max_tokens`, `-s` system message, `-m` model (router), `--think`/`--effort` to `chat_template_kwargs`. Thinking off
also sends `reasoning_effort: null`, because Qwen4's template rejects thinking off together with the server's
default effort.

## `kachelctl pull [model…] [--all] [--update]`

1. Collect the model's files: everything in its source repo matching `source.include`, plus `files` and `mmproj`.
2. If all of them are locked and `--update` is not given, use the lock as is: no network at all. Otherwise resolve
   the revision (the repo's already locked commit, or with `--update` the newest commit of `source.revision`,
   default `main`) and list the tree at that commit (paths, sizes, LFS sha256; Xet-backed repos report it too).
3. Per file: present with the right size and a sha256 matching the lock/remote (hashed once at ~2 GB/s, then
   cached by size + mtime in `~/.local/state/kachelctl/verified.toml`) → keep. Missing → download via
   `/resolve/<commit>/<path>` into `<file>.part` (resumed with a range request), verify size and sha256, rename.
   A local file that differs from the lock is re-fetched; one that differs from the remote without a lock entry
   is only replaced with `--update`.
4. Write the lock entry after each file (`repo`, `revision`, `size`, `sha256`, `template_sha256`), so an
   interrupted pull keeps its progress. `--update` reports changed files and changed chat templates.

`check` and `serve` compare model files with the lock by size only (missing, unpinned, size changed).

## `kachelctl build [--update | --ref <r> | --pr <n>] [--build <name>]`

1. Pick the commit: `--update` fetches and takes `origin/<llama_cpp.track>`; `--ref`/`--pr` fetch that ref or
   pull request; otherwise the locked commit (fetched if the checkout does not know it yet). Without a lock entry
   the shared checkout's current `HEAD` is pinned (`from = "checkout"`).
2. If `<builds_dir>/<name>-<commit12>/build-info.toml` already records this commit with the same cmake flags,
   nothing is compiled (rollback = `git checkout kachel.lock` + `kachelctl build`). `--force` rebuilds.
3. Otherwise move the build's own detached worktree (`<builds_dir>/.work/<name>/src`) to the commit, configure
   (`--fresh` only when the flags changed) and build the needed targets in the persistent cmake tree
   (`.work/<name>/cmake`, incremental), with `<cuda_home>/bin` first in `PATH` and the host compiler added as
   `CMAKE_CUDA_HOST_COMPILER`. The shared checkout is never moved.
4. Copy the binaries plus `build-info.toml` into a temp dir and rename it to `<name>-<commit12>`. Builds are static
   (`BUILD_SHARED_LIBS=OFF`), so old dirs keep working when the work tree moves on.
5. Verify `llama-server --version` reports the commit, write the lock entry (commit, source, effective cmake flags,
   nvcc/host compiler/cmake/driver versions) and run `check`.

## `kachelctl doctor`

Tools (git, cmake, nvcc, host compiler), NVIDIA driver and GPUs via NVML (free VRAM, llama processes holding
VRAM), and per build: pinned and built, `--version` commit vs lock, CUDA arch in the cmake flags vs the GPU,
shared libraries `ldd` cannot find (CUDA toolkit upgraded), toolchain drift since the build, and whether
`--list-devices` sees a CUDA device. Each finding has a stable id (`build.missing-libs`, `gpu.llama-running`, ...).

## `kachelctl bench qwen4 --sweep n-cpu-moe=29..33 --apply`

1. Resolve every variant first (the model as configured as the baseline, then each sweep value as a `--set`), so a
   typo fails before the first measurement; variants with identical args are skipped. Refuse if another llama process
   holds VRAM.
2. Per variant: start llama-server in the background (own process group, log in `~/.local/state/kachelctl/bench/`),
   wait for `/health`, send a warm-up, then the fixed workloads: prose and code generation (512 tokens, temperature 0,
   thinking off, 3 reps), the long prompt twice (prompt speed, prompt-cache reuse). Read VRAM of the process (NVML),
   stop the server, wait until the GPU is free.
3. A server that exits during startup or under load is a failed variant (out of VRAM is named as such).
4. Append each record to `bench/qwen4.jsonl` (build commit, file hashes, resolved args; kernel, driver, CUDA package,
   power limit, free VRAM, governor/EPP, X3D mode) and print it with the delta to the last comparable record and what
   changed since then.
5. `--apply`: if the best variant beats the baseline by more than 3%, write its sweep values into `models.toml`
   (toml_edit, comments kept), reload the config and check that the model now resolves to the measured args;
   otherwise restore the file.

## `kachelctl quality qwen4 [--set cache-type-k=q8_0 --set cache-type-v=q8_0]`

1. KLD: find reference logits for the reference model's file sha, corpus and chunking (metadata sidecar next to the
   logits), preferably from the current build; compute them if there are none (`--kl-divergence-base`).
2. Run llama-perplexity `--kl-divergence` for the control and the variant, with the model's args minus server-only
   and MTP flags; parse the summary (mean / 99% KLD, same top token, PPL ratio). About 20 s per pass here.
3. Prompts: start a server, send the suite, grade, save the answers as markdown, list verdict flips.
4. Append `kld` and `prompts` records to `bench/qwen4.jsonl`.
# Deployment view

## Single host

```
workstation (CachyOS, RTX 5070 Ti, 128 GB RAM)
│
├── user session (dsb)
│   ├── kachelctl serve            foreground today; later systemd --user unit
│   │   └── llama-server :8642     bound to 127.0.0.1
│   │       └── (router mode) llama-server children on internal ports
│   └── clients: browser, Hermes, agents → http://127.0.0.1:8642
│
├── /home (btrfs on LUKS, compress=zstd:1)
│   ├── ~/Projects/local-llm       repo
│   ├── ~/models                   compression=none (set 2026-12-14), not backed up
│   ├── ~/.local/src/llama.cpp     checkout, not backed up
│   └── ~/.local/share/kachelctl   builds per commit, not backed up
└── / (snapper snapshots of root only; /home is not snapshotted)
```

## Network

- **Default:** `127.0.0.1:8642`, no API key needed.
- **LAN or other devices:** bind `0.0.0.0` **only together with** `api_key` in `harness.toml`. *Unverified:* whether
  `--api-key` also protects `/metrics` and `/slots`. Test this before exposing them.
- **Remote** (e.g. estera or other hosts): out of scope. If ever needed, put it behind the existing Traefik with auth
  instead of exposing llama-server directly.

## Backups

The system backup is restic (`restic-backup.timer`, daily, to Infomaniak Swiss Backup, `--exclude-caches`). Its path
list (`/etc/restic/paths`) is deliberately small: irreplaceable or hard-to-rebuild data only.

| Data | Backed up? | Recovery |
|---|---|---|
| `~/models` (tens to hundreds of GB) | **no, intended** | `kachelctl pull` re-downloads exactly the locked revisions, verified by sha256 |
| llama.cpp checkout and builds | no, intended | `kachelctl build` rebuilds the locked commit |
| **this repo** (config, lock, bench history, docs) | **not yet** | **needs a remote (preferred) or a restic path; see open point below** |
| generated state (`~/.local/state/kachelctl`) | no | regenerated |

The repo is small and the only non-rebuildable part. It should get a git remote (private GitHub repo, matching the
other projects), or be added to `/etc/restic/paths`.

## systemd (later)

`kachelctl service install` writes a user unit, but does not enable it:

```ini
[Service]
Type=notify
ExecStart=%h/.cargo/bin/kachelctl serve
Restart=on-failure
TimeoutStartSec=600          # cold model loads take minutes
# optional containment, so a huge mmap'd MoE model cannot starve the desktop:
# MemoryHigh=100G
# MemoryMax=115G
```
# Cross-cutting concepts

## Configuration model and layering

Values are resolved from lowest to highest priority:

1. llama.cpp's built-in defaults, and `general.sampling.*` from the GGUF, which llama.cpp reads itself.
1. `[args]` in `harness.toml`: machine-wide args such as `threads`.
2. `[defaults.args]` in `models.toml`: applies to all models (router `[*]` section).
3. `[families.<arch>]`: per model family, e.g. recommended sampling for Qwen4. Model cards recommend per family, not
   per quant (Lemonade's pattern).
4. The `inherits` chain, then the model entry itself.
5. `--set key=value` on `serve`/`run`, for one start (`key=` removes an arg; `ctx-size` sets the context).
6. Policies on the result: `ctx-size` from `capabilities.context`; `n-cpu-moe` set → `fit=off` + all layers on the
   GPU, otherwise `fit=on` + `fit-target`. Because `--set` comes before the policies, `--set n-cpu-moe=` brings back
   `--fit`.
7. Raw extra args after `--`, appended to the command line unvalidated (llama.cpp: for most flags the last occurrence wins; list flags such
   as `override-tensor` accumulate).

```toml
[defaults.args]
jinja = true
flash-attn = "auto"
parallel = 1
metrics = true

[families.qwen4exp.args]          # keyed by GGUF general.architecture
temp = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0

[models.qwen4]
description = "Qwen4-35B-A3B, Unsloth UD-Q4_K_XL, thinking on"
source = { hf = "unsloth/Qwen4-35B-A3B-GGUF", include = ["UD-Q4_K_XL/*"] }
files = ["UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]   # first = -m, others = --shard
build = "stable"
capabilities = { context = 65536, tools = true, reasoning = true, vision = false }
args = { ctx-size = 65536, lazy-mode = "on", reasoning = "on" }

[models.qwen4-fast]
inherits = "qwen4"
args = { reasoning = "off", temp = 0.7, top-p = 0.8, presence-penalty = 1.5 }
```

## Flag validation

- Flags are a free-form `map<String, toml::Value>` rendered as `--key value`. `true` renders as `--key` and `false`
  as `--no-key`.
- The set of valid flags comes from `--help` of the **pinned** build (`--completion-bash` omits the `--no-*` forms). Unknown keys are an
  error in `check` and a warning on `serve`. Flags the target binary does not take (e.g. server-only flags for
  llama-cli) are dropped.
- Value errors (bad enum, out of range) are not caught statically. `check --spawn` starts the binary with
  `--version` plus the args as a smoke test.
- Router INI keys must be known flags or preset-only keys (`load-on-startup`, `stop-timeout`). Unknown keys make
  llama-server abort, so harness-only data never goes into the INI.

## Capabilities and consistency

`capabilities` describes the model to clients and is checked against `args`:
- `tools = true` requires `jinja`.
- `context` must equal `ctx-size`: the context is pinned, see the fit ADR.
- `vision = true` requires an mmproj in `files` or `mmproj`.
- `reasoning = true` together with `reasoning = "off"` is a warning.

Later, an export to LiteLLM/aihub-core `model_info` (`max_input_tokens`, `supports_function_calling`, …) can be
generated from the same data.

## Reproducibility record (the lock)

See the [lock file ADR](../decisions/2026_12_14_lock_file_for_builds_and_models.md). The lock stores the commit,
cmake flags and toolchain per build, and the repo, revision, path, size and sha256 per file. It also stores a hash of
the effective chat template per model, so silent template changes in re-uploads become visible.

## Errors, logging, output

- `thiserror` error enums per crate. Errors carry context (which model, file or flag). No `unwrap`/`expect`/`panic`
  (clippy deny).
- `tracing` with env-filter (`RUST_LOG`). Logs go to stderr in plain format, which journald accepts as is.
- Every command supports `--json` for scripting. `doctor` findings have stable ids (e.g. `cuda.nvcc-missing`).

## Process supervision

- Children run in their own process group (`process-wrap`), so the whole tree is cleaned up.
- Signals are forwarded. Shutdown is graceful, with a timeout, then a kill.
- Readiness is `/health` with a long timeout. A hung-backend watchdog (no progress while slots are busy) is optional
  for later.

## Security

- Default bind is `127.0.0.1`. Non-local binding requires `api_key`.
- Secrets (HF token, API key) come from the environment or a file outside the repo, never from committed config.
- Downloaded GGUFs are data. Chat templates inside them are Jinja executed by llama.cpp's own engine. Uncensored
  (abliterated) community models are marked in the registry (`provenance = "community"`).

## Performance concepts (Qwen4-class MoE on 16 GB)

- Attention, shared experts and the KV cache go on the GPU. Routed experts of the first N layers go in RAM
  (`n-cpu-moe`, or chosen by `--fit`). Input-layer tensors such as Qwen4's n-gram table always stay on the CPU, and
  `lazy-mode` reads them on demand.
- Never set `override-tensor` together with `--fit`: fit then gives up (`common/fit.cpp`).
- Prompt processing benefits from large `ubatch` (CPU-held expert weights are sent to the GPU once per batch).
- Qwen4 is a **hybrid** model (recurrent plus attention layers):
  - only the attention layers have a KV cache, so `q8_0` KV saves little;
  - `--cache-reuse` and context shift are disabled by llama-server;
  - context checkpoints (`--ctx-checkpoints`, `--checkpoint-min-step`) are what makes prompt caching work.
