# Default port 8642

Status: accepted

## Context

llama-server defaults to 8080, which llama-swap and many development servers also use. Clients (Hermes, agents,
editor plugins) are configured with a fixed base URL, so the port should be stable and collision-free.

## Decision Drivers

- *No collisions* with common defaults: 8080, 8000, 3000, 5000, Ollama 11434, LM Studio 1234, LiteLLM 4000,
  Gradio 7860, koboldcpp 5001, Prometheus 9090.
- *One place to change it*.

## Decision

The default is `127.0.0.1:8642`, set once in `harness.toml` (`port`, `host`). `serve`, `run`, `ask`, `status`,
`chat`, client snippets and the systemd unit all read it from there.

## Consequences

Client configs use `http://127.0.0.1:8642/v1`. In router mode, child servers use free internal ports chosen by
llama-server. Only 8642 is public.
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
# Flat model store in `~/models`, excluded from backups

Status: accepted

## Context

Model files are large (tens to hundreds of GB) and re-downloadable. Most tools (llama.cpp `-hf`, llamactl,
llamastash, RamaLama) use the Hugging Face cache layout (`blobs/`, `snapshots/<rev>/`, `refs/`), which dedupes files
and lets `llama -hf`/`--cache-list` find them. The owner wants models in `~/models`. `/home` is btrfs with zstd
compression. The restic backup (`/etc/restic/paths`) covers only irreplaceable data.

## Decision Drivers

- *Human-browsable paths*: `ls ~/models/unsloth/…` shows the real files.
- *Pinning is already in the lock*: the HF cache's revision handling is not needed for reproducibility.
- *Disk efficiency*: GGUFs barely compress. Qwen4's n-gram table is read in small random pieces, so decompressing
  btrfs extents would add work on every read.
- *Backup scope*: don't spend remote backup space on re-downloadable data.

## Considered Options

- **HF cache layout** (`LLAMA_CACHE=~/models`): interoperable and deduped, but hash-named blobs and symlinks, and
  revisions duplicate files on update.
- **Flat `~/models/<org>/<repo>/<path>`**: simple, readable, one revision at a time per path.

## Decision

- Use the flat layout `~/models/<org>/<repo>/<path as in the repo>`, pinned and verified by `kachel.lock`.
- `~/models` has btrfs compression switched off (`btrfs property set ~/models compression none`, done 2026-12-14).
  Checksums stay on.
- `~/models` is **not** backed up (it is not in `/etc/restic/paths`, by design). Recovery is `kachelctl pull`.

## Consequences

- No dedupe across revisions. `pull --update` replaces files in place, and the old revision is gone unless kept
  elsewhere.
- `llama -hf …` and `--cache-list` won't see these models. kachelctl always passes explicit paths.
- If interop becomes important, an `export`/symlink view into the HF layout can be added without moving files.
# llama.cpp as the inference engine

Status: accepted

## Context

The workstation has a 16 GB GPU and 128 GB RAM. Current useful models (e.g. Qwen4-35B-A3B, 36 GB at 4-bit) don't fit
in VRAM. The engine must place parts of a model in RAM and on disk efficiently, support new architectures quickly,
and serve an OpenAI-compatible API.

## Decision Drivers

- *Models larger than VRAM*: MoE expert offload to the CPU, mmap/lazy loading of huge embedding tables.
- *Day-one support for new models*: Qwen4 (`qwen4exp`) was in llama.cpp master within days.
- *Single user*: throughput under many parallel users does not matter, latency for one user does.
- *Serving features built in*: web UI, OpenAI/Anthropic API, tool calls, router mode, speculative decoding, prompt
  cache.

## Considered Options

- **llama.cpp** (source build): GPU/CPU/disk splitting per tensor; GGUF quants down to 1–2 bit; fast new-arch support;
  llama-server covers UI, API and router. Its CLI changes often.
- **vLLM**: excellent multi-user throughput (paged attention, batching), but needs the model essentially in VRAM. CPU
  offload exists but is slow. Heavy Python stack. aihub-core uses it on a 96 GB GPU, which is not this hardware.
- **mistral.rs** (Rust): supports `qwen4exp` from GGUF, including the n-gram table and MTP. But CPU-placed MoE experts
  fail or crawl on x86 (#2492; #2557 measured 0.26 tok/s vs ~150 tok/s for llama.cpp), the fixes are unmerged, IQ
  quants are unsupported, the bus factor is about 1, and there is no release since 2026-10.
- **Ollama / LM Studio**: wrap llama.cpp but hide the build and flags that need control here.

## Decision

Use llama.cpp, built from source with CUDA (`CMAKE_CUDA_ARCHITECTURES=120`, `GGML_NATIVE=ON`), and integrate through
its binaries (llama-server, llama-cli, llama-bench, llama-fit-params, llama-perplexity). Prepare to call the unified
`llama` binary (`llama serve`, `llama bench`, available since 2026-05) instead, once it is the upstream default.

## Consequences

- Flag churn must be handled: pinned builds plus validation ([registry ADR](2026_12_14_toml_registry_rendered_to_llama_args.md)).
- mistral.rs stays a candidate second backend, to re-evaluate when its x86 CPU-MoE fixes land.
- CUDA toolkit install (`pacman -S cuda`) is a manual prerequisite.
# Lock file for llama.cpp builds and model files

Status: accepted

## Context

llama.cpp master changes several times a day. Hugging Face repos are re-uploaded under the same names (template
fixes, requants). The goal is that the same repo state gives the same setup, and that updates are deliberate and
reversible.

## Decision Drivers

- *Reproducibility* across disk loss and reinstall.
- *Deliberate updates* with a reviewable diff.
- *Cheap rollback*.
- *Detect silent changes* (re-uploads, template edits, toolchain changes).

## Decision

`kachel.lock` (TOML, generated, committed) records:
- **per build**: name, git commit, cmake flags, nvcc/gcc/driver versions;
- **per model file**: repo, revision (commit sha), path, size, sha256 (from the HF API's LFS metadata, verified after
  download), and per model a hash of the effective chat template.

Commands use the locked state by default. Only `build --update` / `pull --update` (or `--ref`/`--pr`) move it.
Builds go into per-commit directories, so rolling back is a `git checkout` of the lock plus selecting an existing
build. sha256 is computed at `pull`/`verify`; `serve` only checks size and mtime against a cache of verified hashes.

## Consequences

- A model that is not on Hugging Face (an imported local GGUF) gets a lock entry with sha256 only (`import`).
- Verified 2026-12-15: the HF tree API returns the LFS sha256 (`lfs.oid`) for Xet-backed repos too.
- Old builds take disk space. `gc` removes builds and files no lock entry references.

## Amendments

- 2026-12-15 (implemented for builds): `kachel.lock` is a tooling file (no comments, flat entries):
  `version = 1` and one `[builds.<name>]` table per build with `commit`, `from` (track branch, tag, `pr/N` or
  `checkout`), `cmake_flags` (effective, incl. `CMAKE_CUDA_HOST_COMPILER`) and plain version strings `nvcc`, `cuda` (pacman
  package providing nvcc and the runtime libraries the binaries load), `cxx`, `cmake`, `driver`. Model file entries come with `pull` (phase 2). Each build dir carries the same record as
  `build-info.toml`, so an existing build is re-adopted into the lock without compiling.
- 2026-12-15: kachelctl's own commit is not in the lock while tool and config share this repo (the commit
  containing the lock already identifies it). It is embedded in the binary (`--version`, `doctor`:
  `kachelctl.stale`). If kachelctl is ever distributed separately from the config repo, add a `generator` field.
- 2026-12-15 (implemented for model files): `[files."<org>/<repo>/<path>"]` with `repo`, `revision` (commit),
  `size`, `sha256` and, for GGUFs with a chat template, `template_sha256`. Keyed by path below `models_dir` because
  variants share files. All files matching `source.include` are pinned (also shards not named in `files`).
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
| Async, processes, signals | `tokio` (process, signal, macros, rt-multi-thread) with `process_group(0)`, `nix` (`killpg`) |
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

## Amendments

- 2026-12-15: `process-wrap` was replaced by `tokio::process::Command::process_group(0)` plus `nix::killpg`: one
  child per `serve` needs nothing more, and it saves a dependency with a moving API. `reqwest` is added with `hub`
  (`pull`); the `/health` probe is a plain HTTP/1.1 request to the local port.
- 2026-12-15: valid flags come from `--help`, not `--completion-bash`, which omits the `--no-*` forms.
- 2026-12-15: `hf-hub` is not used. Its value is the HF cache layout, which the flat store ADR rejected; the
  `hub` crate calls the revision/tree APIs and resolve URLs directly with `reqwest` 0.13 (rustls), resumes with
  range requests and verifies with `sha2`. The token comes from `HF_TOKEN` or the `hf` CLI's token file.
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
# `serve` is a foreground supervisor, systemd-ready from the start

Status: accepted

## Context

For now the owner starts the server by hand. Later it should run as a systemd user service. Designing daemon features
(PID files, detaching, own log files) now would conflict with systemd later. Upstream's `llama service` daemon
(2026-12) covers a different need (a socket control API).

## Decision Drivers

- *Same command* by hand and under systemd.
- *No redesign* when the unit is added.
- *Clean shutdown* of large child processes.

## Decision

`kachelctl serve`:
- runs in the foreground and never daemonizes;
- logs to stderr (journald-compatible);
- reads only files and environment, with no prompts;
- forwards SIGINT/SIGTERM to the child process group, with a grace period, then kills it;
- exits with the child's exit code;
- sends `sd_notify(READY=1)` after `/health` succeeds (a no-op outside systemd).

`kachelctl service install` (later) writes a `Type=notify` user unit with `Restart=on-failure`, a long
`TimeoutStartSec` and optional `MemoryHigh`/`MemoryMax`. It does not enable it.

## Consequences

- No autostart until the owner enables the unit.
- Containment (cgroup memory limits) comes from systemd for free, and `systemd-run --user --scope` can provide the
  same for manual runs.
# Thin orchestrator: no in-process bindings, no API proxy

Status: accepted

## Context

A Rust harness could integrate llama.cpp in three ways: link it via bindings and serve requests itself; sit in front
of llama-server as a proxy; or configure and supervise llama.cpp's binaries.

## Decision Drivers

- *Keep llama-server's features*: web UI, OpenAI/Anthropic API, router, speculative decoding. They evolve weekly.
- *Low maintenance*: the harness must not break on every llama.cpp update.
- *Stable client endpoint*: clients (Hermes, agents) should talk to a well-tested server.

## Considered Options

- **Bindings** (`llama-cpp-2`): full control, but the bindings lag upstream and do not follow semver, every update means
  a CUDA rebuild through a `-sys` crate, and the server would have to be rewritten.
- **Proxy** in front of llama-server: request logs, model swapping, auth. This duplicates the llama.cpp router, adds
  latency and failure modes, and has to track API changes (llamastash and llama-swap do this).
- **Supervisor of binaries**: render config into flags, spawn, health-check, observe.

## Decision

kachelctl builds, configures, starts, supervises and measures llama.cpp binaries. Clients talk to llama-server
directly on port 8642. Multi-model routing uses llama-server's router mode, not our own.

## Consequences

- Per-request logging and statistics come only from llama-server (`/metrics`, `/slots`, logs), not from kachelctl.
- A proxy can still be added later as a separate component if a concrete need appears. This ADR would then be
  superseded.
# TOML model registry, rendered to llama.cpp arguments

Status: accepted

## Context

Each model needs: where its files come from, which files to load, what it can do, and how to launch it. llama-server's
router reads an INI preset with one section per model, where keys are flag names. That INI rejects unknown keys
(`common/preset.cpp`), so it cannot hold download sources, checksums or capabilities. llama.cpp renames flags often.

## Decision Drivers

- *One source of truth* per model, usable for single-model mode, router mode, llama-cli, benchmarks and exports.
- *No code change per flag*: llama.cpp adds and renames flags faster than a typed struct could follow.
- *Still validated*: typos and stale flags must be caught before launch.
- *No copy-paste for variants*.

## Considered Options

- **Router INI as source of truth**: native, but it cannot hold metadata and has no inheritance.
- **Typed struct per flag**: compile-time safety, but constant churn, and new flags cannot be used without a code
  change.
- **Typed TOML for metadata plus a free-form flag map, validated against the pinned build**.

## Decision

`models.toml` holds typed metadata (`source`, `files`, `build`, `capabilities`, `inherits`, `provenance`) and a
free-form `args` map using llama.cpp long flag names. Layering: global defaults, family (GGUF architecture) defaults,
the inheritance chain, the model, then the CLI. kachelctl renders this into argv (llama-server, llama-cli,
llama-bench, each with only the flags it supports) or into a generated router INI. Valid flags come from
`--help` of the pinned build. The format follows mistral.rs's "each key maps to a CLI flag" idea and
aihub-core's capability fields.

## Consequences

- Value errors (bad enums) are only caught by a spawn smoke test, not statically.
- Engine-specific arg tables (`args` for llama.cpp, later e.g. `mistralrs`) keep a second backend possible without a
  format change.
- The generated INI is an artifact in `~/.local/state`, never edited by hand.
# `bench` measures a real llama-server, not llama-bench

Status: accepted

## Context

The roadmap planned `bench` as a wrapper around llama-bench sweeps. The phase 0 tuning runs (2026-12-14, docs/tuning)
showed where llama-bench misleads for this setup:

- llama-bench cannot run speculative decoding, so MTP (+9% prose, +21% code here) is invisible to it.
- Its ranking of `--fit` against pinned `n-cpu-moe` splits did not match the server's.
- Some configurations load and pass llama-bench, then run out of VRAM in the server: CUDA buffers such as the cuBLAS
  workspace and MTP buffers are allocated lazily under load.

## Decision Drivers

- *Measure what is used*\
  The number should describe `kachelctl serve <model>`, with all its args.
- *Comparable over time*\
  The exit criterion of phase 3: an llama.cpp update shows speed and quality deltas.

## Considered Options

- llama-bench sweeps: fast (no server start), but blind to MTP and to failures under load.
- A real server per variant: about 1 minute per variant (7 s load from the page cache, fixed workloads), measures
  exactly the served configuration.

## Decision

- `kachelctl bench` starts llama-server with the model's resolved args (plus `--set` / `--sweep` overrides), measures
  fixed workloads from `prompts/quality.toml` (prose and code generation at temperature 0 with thinking off, a fixed
  long prompt sent twice), and records tok/s, MTP acceptance, prompt-cache reuse, load time and VRAM.
- A variant that does not load or crashes during the measurement is recorded as failed.
- Every record goes to `bench/<model>.jsonl` with build commit, file hashes, resolved args and machine context, and is
  compared with the last record of the same model, variant and workload (`prompts_sha`).

## Consequences

- Sweeps are slower than llama-bench; a 5-value split sweep takes about 6 minutes.
- The workload text is frozen (`prompts/long.md`); changing it starts a new comparison series.
- The bash tuning scripts (autotune, bench, kv-compare) were removed: their steps are `bench --sweep` and `quality`
  calls. The results of the old runs stay in docs/tuning.
# Architecture decisions

Decisions are recorded as ADRs in [`../decisions/`](../decisions/), named `YYYY_MM_DD_short_snake_summary.md`, with the sections Context, Decision Drivers, (Considered Options), Decision and Consequences ([template](../decisions/0000_00_00_template.md)). Reversing an ADR requires a new ADR that supersedes it.

| Date | Decision | Status |
|---|---|---|
| 2026-12-14 | [Default port 8642](../decisions/2026_12_14_default_port_8642.md) | accepted |
| 2026-12-14 | [GPU/CPU split: `--fit` with a pinned context, optional pinned split](../decisions/2026_12_14_fit_policy.md) | accepted |
| 2026-12-14 | [Flat model store in `~/models`, excluded from backups](../decisions/2026_12_14_flat_model_store_outside_backups.md) | accepted |
| 2026-12-14 | [llama.cpp as the inference engine](../decisions/2026_12_14_llama_cpp_as_inference_engine.md) | accepted |
| 2026-12-14 | [Lock file for llama.cpp builds and model files](../decisions/2026_12_14_lock_file_for_builds_and_models.md) | accepted |
| 2026-12-14 | [Rust workspace and crate stack](../decisions/2026_12_14_rust_workspace_and_crate_stack.md) | accepted |
| 2026-12-14 | [`serve` runs one model by default; router mode is opt-in](../decisions/2026_12_14_single_model_default_router_opt_in.md) | accepted |
| 2026-12-14 | [`serve` is a foreground supervisor, systemd-ready from the start](../decisions/2026_12_14_systemd_ready_foreground_supervisor.md) | accepted |
| 2026-12-14 | [Thin orchestrator: no in-process bindings, no API proxy](../decisions/2026_12_14_thin_orchestrator_no_bindings_no_proxy.md) | accepted |
| 2026-12-14 | [TOML model registry, rendered to llama.cpp arguments](../decisions/2026_12_14_toml_registry_rendered_to_llama_args.md) | accepted |
| 2026-12-15 | [`bench` measures a real llama-server, not llama-bench](../decisions/2026_12_15_bench_on_a_real_server.md) | accepted |
# Quality requirements

## Quality scenarios

| Id | Quality | Scenario | Expected response |
|---|---|---|---|
| R1 | Reproducibility | A fresh checkout on the same machine after a disk loss: `build`, `pull`, `serve qwen4` | Same llama.cpp commit and flags. Byte-identical model files (sha256). Identical argv. |
| R2 | Reproducibility | A model repo is re-uploaded upstream | Nothing changes until `pull --update`. The lock diff then shows new sha256 and template hash. |
| S1 | Stability | `build --update` pulls an llama.cpp version that renamed a flag | `check` reports the flag before the next `serve`. The old build still exists and can be selected per model. |
| S2 | Stability | The desktop uses 1 GB more VRAM than when tuned | `--fit` with `fit-target` still loads, with a slightly different split. A pinned `n-cpu-moe` fails loudly, not silently slower. |
| E1 | Extensibility | Add a new model of a known architecture | One `models.toml` entry, `pull`, `serve`. No code change. |
| E2 | Extensibility | A model needs an unmerged llama.cpp PR | `[builds.pr-NNNN]` in `harness.toml`, `build --build pr-NNNN`, and `build = "pr-NNNN"` on that model only. |
| E3 | Extensibility | Try another engine (e.g. mistral.rs) | A new `Backend` impl, or the generic command-template backend. The registry format is unchanged. |
| T1 | Transparency | "Why is it slower than last month?" | `bench` history shows build, args and machine context for both runs. |
| O1 | Operability | Switch to a systemd user service | `service install`, `systemctl --user enable --now`. Same command and config, logs in journald. |
| O2 | Operability | A client sends a model id that is not loaded (router) | It is loaded on demand. In single mode the server answers with the loaded model, and `status` shows which one it is. |

## Quality checks for model output

- `quality <model> --kld`: KL divergence against stored reference logits (llama-perplexity, fixed corpus in
  `~/models/.cache/kld`). The reference records the build that made it; a control run of the model as configured is
  always included: 0 on the reference's build (noise floor), the build's drift on a newer one. `--set` adds a variant
  (KV type), `--reference` compares against another model's logits (a bigger quant). Run after quant changes, KV type
  changes and llama.cpp updates.
- `quality <model> --prompts`: the suite in `prompts/quality.toml` on a real server with the model's own sampling
  (as clients see it), graded by regex or JSON validity where possible, answers saved for review. Verdict flips
  against the previous run are listed; single flips can be sampling noise.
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
| Repo not backed up | high until fixed | loss of config, lock, bench history | Git remote or restic path (chapter 7) |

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
# Glossary

| Term | Meaning |
|---|---|
| **MoE** (mixture of experts) | A model whose feed-forward layers consist of many "experts", of which only a few run per token. Qwen4-35B-A3B: 256 experts, 8 routed + 1 shared active, ~3B parameters active per token. |
| **Expert offload / `n-cpu-moe`** | Keeping the expert weights of the first N layers in system RAM, computed on the CPU, while everything else runs on the GPU. |
| **`--fit`** | llama.cpp's automatic placement: chooses the GPU/CPU split (and context, if not set) to fit free VRAM minus `--fit-target`. |
| **GGUF** | llama.cpp's model file format: weights plus metadata (architecture, tokenizer, chat template, sampling defaults). It can be split into shards (`-0000N-of-0000M`). |
| **Quant** | Reduced-precision weights, e.g. `Q4_K_M`. Unsloth's `UD-*` quants mix precisions per tensor. |
| **n-gram / engram table (PLE)** | Qwen4's ~20B-parameter per-layer token embedding (`per_layer_token_embd`). An input-layer tensor: always on the CPU, read lazily from disk. |
| **MTP** | Multi-token prediction head. A small extra head that drafts upcoming tokens for speculative decoding (`--spec-type draft-mtp`). |
| **Speculative decoding** | A cheap drafter proposes tokens and the model verifies several at once. Faster when drafts are often accepted. |
| **Hybrid model** | A model mixing recurrent layers (e.g. gated delta-net) with attention layers. Only attention layers have a KV cache, and cache reuse/shifting is limited. |
| **KV cache** | Per-token attention state kept during a conversation. It grows with context length. |
| **Context checkpoint** | A saved state at a position in the prompt, which lets hybrid models resume from a shared prefix. |
| **Router mode** | llama-server without `-m`, serving several models from a preset INI, one child process per loaded model. |
| **Abliterated** | A community-modified model with the "refusal direction" removed from its weights. |
| **Model id** | The name of an entry in `models.toml`. Clients send it as `"model"`. |
| **Build** | A named llama.cpp build (`stable`, `pr-NNNN`) pinned to a commit in the lock. |
| **Lock** | `kachel.lock`: the pinned state of all builds and model files. |
# Tuning log: qwen4 (Qwen4-35B-A3B, Unsloth UD-Q4_K_XL)

Newest first. This file holds the conclusions. Since 2026-12-15 every measurement is a record in
[bench/qwen4.jsonl](../../bench/qwen4.jsonl) (`kachelctl bench qwen4 --history`); the phase 0 runs (autotune,
kv-compare) live in `qwen4/<date>/`.

## 2026-12-15: kachelctl baseline on llama.cpp `fdbe49388`

First runs of `kachelctl bench` / `quality` (real server, models.toml config: n-cpu-moe 31, MTP, f16 KV, 128k):

- Speed: prose **65.3 / 66.0** tok/s, code **76.3 / 76.7**, prompt ~2590 tok/s, MTP acceptance 74%, load 7 s,
  13.5 GB VRAM. Two runs a minute apart differ by ≤1% (stdev of the 3 reps ≤0.7): with `load-mode none` the noise
  of the mmap days is gone, so differences above ~3% are real.
- Split: `n-cpu-moe=26` runs out of VRAM at load (KV cache allocation); **32 is 8% slower on code** (70.4) and 3%
  slower on prose than 31.
- KLD (`quality --kld`, the kv-compare reference adopted): control 0 / PPL ×1.0046, q8_0 KV 0.0321 / 95.6% same top.
  Identical to kv-compare.
- Prompt suite: 4 of 4 graded prompts pass (reasoning with and without thinking, facts, JSON in a code fence).
- Note: the AMD X3D driver is in `frequency` mode (the scheduler prefers the non-V-cache CCD). Recorded with every
  run; `cache` mode is an untested comparison.

## 2026-12-15: KV re-check on llama.cpp `fdbe49388` (build `stable-fdbe493884ea`)

`kv-compare.sh` with a fresh f16 reference from this build ([logs](qwen4/kv-compare_2026-12-15_0955/)):
f16 control KLD 0.000000 / same top 100%; **q8_0 KLD 0.0321, same top 95.6%, PPL ratio 1.010**: unchanged from
build 13314 (0.0324 / 95.6%). The fallback is still taken for quantized KV, so f16 stays. (The control's PPL ratio
1.0046 with KLD 0 is identical in every run: an offset of the stored reference, not a difference.)

## 2026-12-15: KV cache type, KL divergence (`scripts/kv-compare.sh`, 4 × 8k-token chunks of docs + C++)

| run vs f16 reference | mean KLD | same top token | PPL ratio |
|---|---|---|---|
| f16 (control) | 0.000000 | 100.0% | - |
| q8_0 | 0.0321 | 95.6% | 1.010 |
| K f16 / V q8_0 | 0.0324 | 95.4% | 1.008 |
| K q8_0 / V f16 | 0.0315 | 95.4% | 1.010 |
| **f16, `LLAMA_KV_ROWS_DISABLE=1`** | **0.0332** | **95.6%** | 1.009 |

Every non-f16 variant drifts by the same amount, and so does f16 with the fused path switched off: the cause is not
KV precision but the code path. Qwen4's sparse attention has a fused path (flash attention over the selected K/V rows,
`ggml_flash_attn_ext_rows`) and a dense-mask fallback; the fused path is probed at context creation with the actual KV
types, and apparently only f16 passes (build 13314). The fallback predicts worse (PPL 2.415 vs 2.392).
This explains the German code-switching and the weaker Rust answer in the q8_0 quality run.

Decision: **f16 KV everywhere.** `qwen4`: 128k, `N_CPU_MOE=31` (~64 prose / 73 code tok/s);
`qwen4-long`: 256k, `N_CPU_MOE=38` (~57 / 65). Re-check q8_0 after llama.cpp updates (worth an upstream issue:
fused vs fallback sparse attention disagree by KLD 0.033).

## 2026-12-14: stage 5, context size ([report](qwen4/2026-12-14_2334/summary.md))

**Speed vs. filled context** (llama-bench, no MTP, q8_0 KV, 30 CPU layers): tg 61 → 62 → 58 → 58 tok/s at depth
0 / 16k / 64k / 127k; pp 4342 → 3432. Sparse attention (indexer picks top 2048 tokens; 30 of 40 layers recurrent):
a full context costs ~5% generation speed.

**Context × KV type, MTP on**, tightest split that survived a real server under load:

| ctx | KV | n-cpu-moe | prose | code | pp long | MTP accept |
|---|---|---|---|---|---|---|
| 64k | f16 | 26 | 70 | 78 | 2996 | 69% |
| 64k | q8_0 | 25 | 77 | 90 | 3054 | 77% |
| 128k | f16 | 30 | 64 | 73 | 2763 | 69% |
| **128k** | **q8_0** | **27** | **70** | **82** | 2925 | 74% |
| 256k | f16 | 37 | 57 | 65 | 2416 | 74% |
| 256k | q8_0 | 33 | 62 | 69 | 2585 | 74% |

`llama-fit-params` (without MTP, 1.5 GB margin) predicted the tightest MTP split within −1..+2 layers (64k/f16: 27 vs
26, 256k/q8_0: 31 vs 33, others exact). Autotune now starts its search one layer below fit's estimate (was three).

Decisions:
- *(superseded 2026-12-15, see KV cache section: f16 only)* **`qwen4`: 128k, q8_0 KV, `N_CPU_MOE=28`** (tightest 27 + 1 margin): same speed as the old 64k/f16 profile.
- **`qwen4-long`: 256k, q8_0 KV, `N_CPU_MOE=34`**: −12% prose, −16% code vs `qwen4`. Separate profile rather than
  default because of that.
- 256k with f16 (−19%/−21%) not used.
- Open: q8_0 KV quality. Its higher MTP acceptance may be sampling noise; check with stage 4 (`--stages 4`).

## 2026-12-14: stage 3 re-run 2, MTP ([report](qwen4/2026-12-14_2325/summary.md))

| variant | tg prose | tg code | pp long |
|---|---|---|---|
| `--fit` | 59.8 | 60.1 | 3101 |
| pinned 24 | 66.7 | 66.6 | 3238 |
| **MTP, pinned 26** | **72.4** | **80.4** | 3015 |

MTP adopted (+9% prose, +21% code, −7% prompt speed). 24 + MTP does not start, 26 crashed under load in the previous
run and survived here: the edge. Profile uses **27** (one layer margin) until stage 5 measures it per context size.

## 2026-12-14: autotune stage 3 re-run ([report](qwen4/2026-12-14_2311/summary.md))

Confirms run 2: pinned 24: 63.4 / 64.3 tok/s (prose/code) vs `--fit` 59.4 / 59.1. MTP with pinned 24 OOM'd at
start; with 26 it started, then crashed on the first request: the cuBLAS workspace is allocated lazily
(`cudaMalloc ... cublas_workspaces: out of memory`), so "the server started" is not "it fits". Autotune now counts a
crash under load as a failure and keeps stepping up (24..30, then `--fit`). Next: stage 5 (context size) and MTP.

## 2026-12-14: autotune run 2 ([report](qwen4/2026-12-14_2259/summary.md))

Measurements are trustworthy now: control re-run drift 1.3% (run 1: 13%), thanks to `load-none`. Caveat: the same
config measured 69.2 tok/s in stage 1 and 65.4 a few minutes later in stage 2 (~5%, possibly thermal), so
differences under ~5% count as ties.

| Finding | Decision |
|---|---|
| ubatch 2048 vs 512: pp 4540 vs 2374 (×1.9), tg 69.2 vs 69.3 | **adopted** `UBATCH=2048 BATCH=4096` |
| real server, 64k ctx: pinned `n-cpu-moe` 24: 64.0 tok/s (prose and code) vs `--fit` 59.6; `--fit` now offloads from layer 13.5 (bigger batch buffers) | **adopted** `N_CPU_MOE=24` (+7%, and the same on every start) |
| threads: 16 / 16 pinned / 8 V-cache / 8 other CCD all within 64.3–67.1 | **keep 16 threads, no pinning**; run 1's V-cache "win" was noise |
| lazy-mode off: tg same, pp +2.5%, +11.5 GB resident RAM | keep `on` (within noise) |
| mmap vs load-none re-confirmed: pp 2623 vs 4416 | `LOAD_MODE=none` stays |
| MTP: server OOM'd with pinned 24 + MTP buffers (~620 MB) | open: autotune now retries MTP with +2/+4 CPU layers |

## 2026-12-14: autotune run 1 ([report](qwen4/2026-12-14_2243/summary.md))

**Measurement noise:** the identical config (8 threads on the V-cache CCD, mmap) gave 75.1 and 66.1 tok/s one minute
apart; within-run stddev was only ±0.3–0.9. Across separate mmap'd llama-bench runs tg scatters 66–75 tok/s, so
differences below ~13% between mmap runs are not evidence. Likely cause (unverified): page mapping differs per mmap load.

| Finding | Decision |
|---|---|
| `--load-mode none`: pp 2355 vs ~1100 tok/s (×2.2), tg at the top of the range | **adopted** (`LOAD_MODE=none` in the profile) |
| `--fit` 66.2 tok/s vs pinned `n-cpu-moe` 24: 60.2 (22 OOMs once the 64k KV cache is allocated) | **keep `--fit`**; it places ~22.5 layers on the CPU (part of layer 17 plus 18–40) |
| Prompt cache: 2nd identical long prompt processed 4 of 4131 tokens | works as is |
| 8 threads pinned to V-cache CCD (75.1) vs 16 threads (69.4) | open: within mmap noise, re-measure with `load-none` |
| ubatch 512 vs 2048 | open: measured without `load-none` |
| MTP: +3% prose tg (68.3 vs 66.2), −13% pp, 61% accepted; in the quality run with MTP on: code 75, JSON 95, German 56 tok/s | open: re-measure with the new code speed prompt |
| Quality: reasoning (300), cantons, JSON all pass; JSON wrapped in a code fence | fine |
| Thinking is long: 1694 tokens for the canton question, 6908 for the Rust function | consider `REASONING_EFFORT=low` / `qwen4-fast` for everyday use |

Script fixes after this run: memory mode applied in every stage (stage 1 ran without it), control re-run with drift
warning, code speed prompt for MTP.

## 2026-12-14: baseline (first start, untuned)

- llama.cpp build 13314 (`1c67757a4`), CUDA 13.5, gcc 16.2.1, driver 620.85.02
- `./serve.sh` defaults: `--fit on --fit-target 1536`, ctx 65536, f16 KV, ubatch 512, 16 threads, lazy-mode on, MTP off
- Load: 3.8 s (file in page cache right after download)
- `--fit` placed some expert layers on the CPU by itself (log: "tensor overrides to CPU are used with mmap"); exact split not logged
- The MTP head (`blk.40.nextn.*`) is part of the GGUF; unused while MTP is off
- **Generation: 61.1 tok/s** average over 2572 tokens (64 → 59 tok/s as the context filled to 2.6k); browser chat, thinking on
- Prompt speed not measured yet (31-token prompt only)

Next: `scripts/autotune.sh` (split × ubatch, threads/pinning, memory modes, MTP, quality).
//! Minimal GGUF header reader: metadata key/values only, never tensor data.
//!
//! Format: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>. Versions 2 and 3 are supported
//! (both use 64-bit lengths). Arrays are skipped and only their length and element type are kept, so
//! reading a header with a 150k-entry vocabulary stays cheap.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"GGUF";
/// Upper bound for a single string (chat templates are the largest, a few hundred KiB).
const MAX_STRING: u64 = 64 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{path}: not a GGUF file")]
    NotGguf { path: PathBuf },
    #[error("{path}: unsupported GGUF version {version}")]
    Version { path: PathBuf, version: u32 },
    #[error("{path}: malformed metadata: {reason}")]
    Malformed { path: PathBuf, reason: String },
}

pub type Result<T> = std::result::Result<T, Error>;

/// A metadata value. Arrays are not materialised.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array { elem_type: u32, len: u64 },
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
}

/// Iterates the metadata key/value pairs of a GGUF file.
pub struct Reader<R> {
    inner: R,
    path: PathBuf,
    remaining: u64,
}

impl Reader<BufReader<File>> {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|source| Error::Io {
            path: path.to_owned(),
            source,
        })?;
        Reader::new(BufReader::new(file), path)
    }
}

impl<R: Read> Reader<R> {
    pub fn new(mut inner: R, path: &Path) -> Result<Self> {
        let path = path.to_owned();
        let mut magic = [0u8; 4];
        read_exact(&mut inner, &mut magic, &path)?;
        if &magic != MAGIC {
            return Err(Error::NotGguf { path });
        }
        let version = u32::from_le_bytes(read_array(&mut inner, &path)?);
        if !(2..=3).contains(&version) {
            return Err(Error::Version { path, version });
        }
        let _tensor_count = u64::from_le_bytes(read_array(&mut inner, &path)?);
        let kv_count = u64::from_le_bytes(read_array(&mut inner, &path)?);
        Ok(Reader {
            inner,
            path,
            remaining: kv_count,
        })
    }

    /// The next key/value pair, or `None` after the last one.
    pub fn next_kv(&mut self) -> Result<Option<(String, Value)>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        let key = self.string()?;
        let ty = self.u32()?;
        let value = self.value(ty)?;
        Ok(Some((key, value)))
    }

    /// Finds one key, reading only as far as needed.
    pub fn find(&mut self, key: &str) -> Result<Option<Value>> {
        while let Some((k, v)) = self.next_kv()? {
            if k == key {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }

    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::Uint(u8::from_le_bytes(self.array()?).into()),
            1 => Value::Int(i8::from_le_bytes(self.array()?).into()),
            2 => Value::Uint(u16::from_le_bytes(self.array()?).into()),
            3 => Value::Int(i16::from_le_bytes(self.array()?).into()),
            4 => Value::Uint(self.u32()?.into()),
            5 => Value::Int(i32::from_le_bytes(self.array()?).into()),
            6 => Value::Float(f32::from_le_bytes(self.array()?).into()),
            7 => Value::Bool(u8::from_le_bytes(self.array()?) != 0),
            8 => Value::String(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()?;
                for _ in 0..len {
                    self.skip(elem_type)?;
                }
                Value::Array { elem_type, len }
            }
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.array()?)),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            other => return Err(self.malformed(format!("unknown value type {other}"))),
        })
    }

    fn skip(&mut self, ty: u32) -> Result<()> {
        let size: u64 = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => self.u64()?,
            9 => return Err(self.malformed("nested arrays are not supported".into())),
            other => return Err(self.malformed(format!("unknown array element type {other}"))),
        };
        let copied =
            io::copy(&mut (&mut self.inner).take(size), &mut io::sink()).map_err(|source| Error::Io {
                path: self.path.clone(),
                source,
            })?;
        if copied != size {
            return Err(self.malformed("unexpected end of file".into()));
        }
        Ok(())
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(self.malformed(format!("string of {len} bytes")));
        }
        let mut buf = vec![0u8; len as usize];
        read_exact(&mut self.inner, &mut buf, &self.path)?;
        String::from_utf8(buf).map_err(|_| self.malformed("string is not UTF-8".into()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        read_array(&mut self.inner, &self.path)
    }

    fn malformed(&self, reason: String) -> Error {
        Error::Malformed {
            path: self.path.clone(),
            reason,
        }
    }
}

/// `general.architecture` of a GGUF file (e.g. `qwen4exp`, `llama`).
pub fn architecture(path: &Path) -> Result<String> {
    match Reader::open(path)?.find("general.architecture")? {
        Some(Value::String(arch)) => Ok(arch),
        Some(_) => Err(Error::Malformed {
            path: path.to_owned(),
            reason: "general.architecture is not a string".into(),
        }),
        None => Err(Error::Malformed {
            path: path.to_owned(),
            reason: "no general.architecture".into(),
        }),
    }
}

fn read_exact(r: &mut impl Read, buf: &mut [u8], path: &Path) -> Result<()> {
    r.read_exact(buf).map_err(|source| match source.kind() {
        io::ErrorKind::UnexpectedEof => Error::Malformed {
            path: path.to_owned(),
            reason: "unexpected end of file".into(),
        },
        _ => Error::Io {
            path: path.to_owned(),
            source,
        },
    })
}

fn read_array<const N: usize>(r: &mut impl Read, path: &Path) -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    read_exact(r, &mut buf, path)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn header(kvs: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(MAGIC);
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend(kvs.to_le_bytes());
        out
    }

    #[test]
    fn reads_scalars_and_skips_arrays() -> Result<()> {
        let mut data = header(3);
        // tokenizer.ggml.tokens: array of 2 strings
        string(&mut data, "tokenizer.ggml.tokens");
        data.extend(9u32.to_le_bytes());
        data.extend(8u32.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        string(&mut data, "a");
        string(&mut data, "bc");
        // qwen4exp.block_count: u32
        string(&mut data, "qwen4exp.block_count");
        data.extend(4u32.to_le_bytes());
        data.extend(40u32.to_le_bytes());
        // general.architecture: string
        string(&mut data, "general.architecture");
        data.extend(8u32.to_le_bytes());
        string(&mut data, "qwen4exp");

        let mut reader = Reader::new(data.as_slice(), Path::new("test.gguf"))?;
        assert_eq!(
            reader.next_kv()?,
            Some((
                "tokenizer.ggml.tokens".into(),
                Value::Array { elem_type: 8, len: 2 }
            ))
        );
        assert_eq!(
            reader.next_kv()?,
            Some(("qwen4exp.block_count".into(), Value::Uint(40)))
        );
        assert_eq!(
            reader.find("general.architecture")?,
            Some(Value::String("qwen4exp".into()))
        );
        assert_eq!(reader.next_kv()?, None);
        Ok(())
    }

    #[test]
    fn rejects_non_gguf() {
        let data = b"GGML\x03\x00\x00\x00";
        assert!(matches!(
            Reader::new(&data[..], Path::new("x")),
            Err(Error::NotGguf { .. })
        ));
    }

    #[test]
    fn truncated_is_malformed() {
        let mut data = header(1);
        string(&mut data, "general.architecture");
        assert!(matches!(
            Reader::new(data.as_slice(), Path::new("x")).and_then(|mut r| r.next_kv()),
            Err(Error::Malformed { .. })
        ));
    }
}
