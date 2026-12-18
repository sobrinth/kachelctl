# kachelctl

A command-line tool that turns one Linux workstation with an NVIDIA GPU into a dependable local LLM host, built on
[llama.cpp](https://github.com/ggml-org/llama.cpp).

kachelctl does not run models itself. It manages the configuration work around llama.cpp, which otherwise decays fast:

- **Builds llama.cpp reproducibly.** It builds a pinned commit, a release archive or a pull request into one
  directory per commit, and records the toolchain (nvcc, gcc, driver) in a lock file. Updates happen only when you ask,
  and a rollback is a `git checkout` of the lock.
- **Fetches models reproducibly.** It downloads GGUF files from Hugging Face at a pinned revision, checks each against
  its sha256 and pins it in the lock.
- **Keeps a TOML model registry.** One entry per model or mode (context, GPU/CPU split, sampling, thinking,
  speculative decoding), with inheritance and per-architecture defaults, rendered to llama.cpp flags. `check`
  validates the flags against the build you actually have.
- **Serves models.** `serve` / `start` runs llama-server with a web chat UI and an OpenAI- and Anthropic-compatible
  API on one port, either one model or a router that switches between models per request. A small admission
  coordinator in front of it keeps parallel requests from overflowing the shared KV cache (agent harnesses send a
  compaction request next to the running step). It also runs as a systemd user unit, and can save and restore
  prompt-cache slots.
- **Measures instead of guessing.** `bench` measures speed on a real llama-server and can sweep any flag
  (`--sweep n-cpu-moe=28..34`), writing the winner back into the registry. `quality` measures KL divergence against
  reference logits and runs a prompt suite. Every result is stored with build, args and machine state, and compared
  with the last comparable run.

The repo also contains a complete, documented tuning of **Qwen4-35B-A3B** (36 GB in 4 bit) on a 16 GB GPU. Experts
live in RAM behind an MoE cache, with q8_0 KV and MTP drafting, reaching 190–200 tok/s at 128k context and ~130 tok/s at
256k with two parallel agent slots. See [docs/tuning/qwen4.md](docs/tuning/qwen4.md).

> **Status:** a personal tool, published as is. It is developed and tested on one machine: Ryzen 9 7950X3D,
> 128 GB RAM, RTX 5070 Ti 16 GB, Arch-based Linux. Expect to adapt paths and flags for yours. Linux + NVIDIA + systemd
> only.

## Requirements

- Linux with systemd (for `start`/`stop`/`logs`; `serve` runs in the foreground without it)
- an NVIDIA GPU with driver and CUDA toolkit (`nvcc`), `cmake`, `git`, a C++ compiler nvcc supports
- a recent stable Rust toolchain (1.88 or newer) to build kachelctl
- disk and RAM for the models you want (the example models are ~36 GB each)

## Quick start

```sh
git clone <this repo> && cd local-llm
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
| `harness.toml` | you | this machine: models dir, host/port, llama.cpp builds and cmake flags, machine-wide args |
| `models.toml` | you, `bench --apply` | the model registry: sources, files, capabilities, llama.cpp args, inheritance |
| `kachel.lock` | `build`, `pull` | pinned llama.cpp commits + toolchain, model file revisions + sha256 |
| `bench/<model>.jsonl` | `bench`, `quality` | measurement history with build, args and machine context |
| `prompts/` | optional | replaces the built-in benchmark workload |

Both TOML files start with `version = 1`, the config format. kachelctl knows which formats it reads and says so
when a file is newer than the binary. Any file may be a symlink (into a dotfiles repo, say): kachelctl writes through
it. `examples/` holds the reference machine's config as a starting point. Model files go to `models_dir` (default
`~/models`), builds to `~/.local/share/kachelctl/builds`, logs and runtime state to `~/.local/state/kachelctl`.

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
kachelctl run [model] [--set key=value] [-- llama-cli args]                    # chat in the terminal
kachelctl status                                 # server, model, speeds, MTP acceptance, VRAM
kachelctl ask "prompt" [--think off] [--effort high] [--temp 0.5] [-m model]   # one prompt, streamed
kachelctl slot save|restore|list|rm <name>       # processed context to disk and back

kachelctl bench [model] [--sweep key=v1,v2|a..b:step]... [--apply] [--history] # speed on a real server
kachelctl bench [model] --scenario cache         # tokens re-processed: next turn, regenerate, edit, switch
kachelctl quality [model] [--kld|--prompts] [--set key=value] [--reference model]
```

The API is OpenAI-compatible at `http://127.0.0.1:8642/v1` (model name = model id). `--set` overrides an arg for one
start (`--set n-cpu-moe=` removes it). Shell completion: `COMPLETE=fish kachelctl | source` (likewise `bash`, `zsh`).

Agent harnesses (opencode, Claude Code, …): setup and test results in [docs/agents.md](docs/agents.md).

## Repository layout

```
crates/kachelctl   the CLI: serve/supervise, admission proxy, bench, quality, build, pull, …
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
