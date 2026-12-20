# Building block view

## Level 1: repository and files

```
kachelctl/                      (git: the tool, examples and docs)
├── crates/                     the Rust workspace (below)
├── examples/                   harness.toml + models.toml of the reference machine: the starting config
├── prompts/                    fixed workloads, compiled into kachelctl: speed prompts, long.md (frozen), quality suite
├── scripts/                    tuning experiments (bash, drive kachelctl)
├── docs/arc42/                 this documentation
├── docs/tuning/                tuning results of the reference machine, history/ = its bench history
└── CHECKLIST.md                setup and usage walkthrough

~/.config/kachelctl/            the live config (ADR config dir outside the repo), versioned separately
├── harness.toml                machine settings: paths, port, CUDA arch, threads, fit target, builds
├── models.toml                 model registry: sources, files, capabilities, flags, variants
├── kachel.lock                 generated: llama.cpp commits + toolchain, HF revisions + sha256
├── bench/<model>.jsonl         benchmark history (with build id and machine context)
├── templates/                  optional chat-template overrides (.jinja), referenced from models.toml
└── prompts/                    optional: replaces the built-in workload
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
| `kachelctl` | Parse commands, load config, call the other crates, print results; supervise llama-server and run the admission coordinator (`proxy`) in front of it | Global `--json` for machine-readable output. |
| `config` | Parse with `deny_unknown_fields`, resolve `inherits` and architecture defaults, check capabilities against args, read/write the lock | Pure: no I/O besides reading and writing files. Fully unit-testable. |
| `backend` | `trait Backend { build, known_flags, render_single, render_router, health }`. The `llama_cpp` impl knows cmake, the binaries, the INI format and the flags from `--help` | A second engine is a second impl. A "generic" backend (command template with `{model}`/`{port}`) is a cheap option for experiments. |
| `hub` | HF API (`/api/models/<repo>/revision/<rev>`, tree with LFS sha256), downloads with resume, sha256 verification | Own client on reqwest. Token from `HF_TOKEN`, else the `hf` CLI's token file. |
| `gguf` | Read architecture, layer/expert counts, native context, chat template, `general.sampling.*` defaults | About 1k LOC, like most orchestrators; header only. |

## Commands

| Command | Purpose | Phase |
|---|---|---|
| `build [--build <name>] [--update \| --ref <r> \| --pr <n>]` | Build llama.cpp at the locked commit into its own dir; apply `[builds.X] patches`; record commit, cmake flags, patches, nvcc/gcc/driver | 1 |
| `check` | Validate config: unknown flags for the pinned build, missing files, capability/args consistency, lock drift | 1 |
| `doctor` | Driver/CUDA/nvcc, sm_120 in the build, `--list-devices`, binary vs lock, free VRAM; findings with stable ids | 1 |
| `pull [model…] [--update]` | Download locked files and verify sha256; `--update` moves to the newest revision | 2 |
| `inspect <model\|file>` | GGUF metadata, sizes, recommended sampling (from GGUF or model card) | 2 |
| `plan <model>` | `llama-fit-params` for the model's args: the split and memory `--fit` would choose (not built: `bench --sweep` answers the practical question) | later |
| `run <model>` | Terminal chat via llama-cli (same model entry) | 2 |
| `serve [model] [--router]` | Start llama-server, single model by default, behind the admission coordinator on :8642; supervise; print the command | 2 |
| `start`, `stop`, `restart`, `logs [-f]` | The same `serve` as a transient systemd user unit; journal | 5 |
| `sleep` | Model asleep now, in place: router mode `POST /models/unload`; single mode `POST /sleep`, which the build patch adds (an unpatched build refuses) | 5 |
| `status` | Up/down, sleeping, loaded models, `/props`, `/metrics`, the coordinator's `/admission`, VRAM (NVML); never `/slots` (it would keep the model awake) | 2 |
| `stats` | What the server served: session + all-time totals (tokens, cache hits, MoE cache, requests), accumulated across restarts by sampling in `serve` | 2 |
| `ask "…" [-m model]` | One prompt to the running server: thinking, answer, tok/s, MTP acceptance | 2 |
| completions | `COMPLETE=fish kachelctl \| source` (clap_complete dynamic: model ids, builds) | 2 |
| `bench <model> [--sweep k=v,…] [--apply]` | Speed on a real llama-server per variant (ADR), stored to `bench/*.jsonl` in the config dir with full context | 3 |
| `quality <model>` | KL divergence against stored reference logits via llama-perplexity (control + `--set` variant, `--reference` model); prompt suite | 3 |
| `slot list\|save\|restore\|rm` | Save the processed context to disk and restore it (also after a restart) | 4 |
| `service install` | Write `~/.config/systemd/user/kachelctl.service` (not enabled) | 5 |
| `import <file>`, `du`, `gc` | Adopt existing GGUFs into the lock; disk usage; delete files no lock entry references | 5 |
| later: `chat [model]` | Terminal REPL against the running server | 5 |
