# Local Qwen4 with llama.cpp: checklist

A walkthrough on the reference machine. Commands are for Arch (pacman) and fish; on other systems install the same
packages your way. Numbers are from this machine.

**Machine:** Ryzen 9 7950X3D (16C/32T, AVX-512) · 128 GB RAM · RTX 5070 Ti 16 GB (Blackwell, sm_120) · CachyOS · NVIDIA driver 620.

**Model:** Qwen4-35B-A3B, released 2026-12-04 under Apache-2.0. It is a mixture-of-experts (MoE) model: 35B parameters in total, but only about 3B are active per token. It is a hybrid thinking model (thinking can be switched on and off), has a context window of up to 1M tokens, and adds a 20B "n-gram/engram" embedding table and a multi-token-prediction (MTP) head.

**Why llama.cpp:** in the 4-bit Unsloth quant (`UD-Q4_K_XL`) the model is 36 GB, which does not fit in 16 GB of VRAM. llama.cpp can split each layer: attention and the shared expert run on the GPU, some of the routed experts sit in RAM and run on the CPU, and the 11.5 GB n-gram table is memory-mapped from disk. Because only about 3B parameters are active per token, the CPU share stays fast enough. vLLM and other GPU-only servers would need the whole model in VRAM.

```
kachelctl/                          (this repo)
├── CHECKLIST.md                    ← this file
├── crates/                         ← kachelctl (Rust)
├── examples/                       ← harness.toml + models.toml to start from
└── prompts/                        ← fixed workloads (built into kachelctl): speed prompts, long.md, the quality suite

~/.config/kachelctl/                (your config, keep it in git, e.g. in your dotfiles)
├── harness.toml                    ← machine: models dir, server host/port, llama.cpp builds, router
├── models.toml                     ← one entry per model/mode (source, context, split, sampling, thinking)
├── kachel.lock                     ← pinned llama.cpp commit + toolchain, model file revisions + sha256 (tool-written)
└── bench/<model>.jsonl             ← measurement history (kachelctl bench / quality), with build and machine context
```

---

## 1. Install prerequisites (one time)

- [ ] Install the CUDA toolkit (the driver alone has no `nvcc`):
  ```fish
  sudo pacman -S cuda
  ```
  It installs to `/opt/cuda`. `kachelctl build` puts it first in `PATH` and passes the host compiler from `harness.toml` (`host_compiler`, the `NVCC_CCBIN` of the cuda package), so you don't need to change your shell config.
- [ ] Install kachelctl (Rust toolchain needed) and create your config from the examples:
  ```fish
  cargo install --path crates/kachelctl
  mkdir -p ~/.config/kachelctl
  cp examples/harness.toml examples/models.toml ~/.config/kachelctl/
  ```
  Edit `~/.config/kachelctl/harness.toml` for your machine (`threads`, `CMAKE_CUDA_ARCHITECTURES`, `cuda_home`,
  `host_compiler`). `kachel.lock` and `bench/` appear there once you build, pull and bench.
  Reinstall after every change to `crates/` (`kachelctl doctor` warns when the installed binary is stale).
- [ ] Shell completion (fish; completes model ids and builds from the config):
  ```fish
  mkdir -p ~/.local/share/fish/vendor_completions.d
  echo 'COMPLETE=fish kachelctl | source' > ~/.local/share/fish/vendor_completions.d/kachelctl.fish
  ```
- [ ] Already present: `git`, `cmake`, `gcc`.
- [ ] Optional: `sudo pacman -S nvtop` to watch VRAM and GPU load while tuning.

> Don't use the repo `llama-cpp` package: it is CPU-only. The AUR `llama.cpp-cuda-git` works, but building it yourself lets you pin a version and test pull requests, which matters for a model that is only days old.

## 2. Build llama.cpp

- [ ] `kachelctl build`
  - Clones to `~/.local/src/llama.cpp` if needed and builds the commit pinned in `kachel.lock` into `~/.local/share/kachelctl/builds/<name>-<commit>/bin`, with the cmake flags from `harness.toml`: `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=120` (the RTX 50xx architecture), `GGML_NATIVE=ON` (Zen 4 / AVX-512, which matters for the experts that run on the CPU).
- [ ] Check: `kachelctl doctor` (driver, nvcc, GPU, build commit, the build sees the 5070 Ti).
- Qwen4 uses the `unsloth` build: `kachelctl build --build unsloth` (`--update` for the newest release, `--ref <release tag>`).
- Updating later: `kachelctl build --update` (newest master), `--ref b12345` (a tag or commit), `--pr <number>` (a pull request). The lock records the commit; roll back with `git checkout kachel.lock && kachelctl build` in the config dir (old builds are reused, not recompiled). Scripts get the pinned binaries from `kachelctl bin`.
- Patched builds: `[builds.X] patches` in `harness.toml` lists patch files (paths relative to the config dir), applied to the source after checkout/extraction. The lock records each patch's sha256, and an existing build is reused only with the same commit, flags and patches. `sleep.patch` adds `POST /sleep` to llama-server (upstream issue #24153), which `kachelctl sleep` needs for a single model.

## 3. Download the model into ~/models

- [ ] `kachelctl pull qwen4`: Unsloth `UD-Q4_K_XL`, 36.2 GB in two parts. Part 2 (11.5 GB) is the n-gram table.
  Interrupted downloads resume; just run it again. Every file is checked against its sha256 and pinned in `kachel.lock` (revision, size, hash), so a later `pull` gets exactly the same files. `pull --update` moves to the repo's newest revision.
- Other models in `models.toml` (`kachelctl list`; `kachelctl check` says which are not downloaded):

  | model | size | when |
  |---|---|---|
  | `qwen4` | 36.2 GB | **default**: best balance, thinking on (effort low), 128k context |
  | `qwen4-agent` | (same files) | agent harnesses and long documents: 256k context, 2 parallel requests |
  | `qwen4-vision` | +0.9 GB | adds image input |
  | `qwen4-abliterated-ud`, `-agent` | ~35 GB | uncensored, see section 6 |

- Any other GGUF: add an entry to `models.toml` (section 7), then `kachelctl pull <id>`.
- Look inside a model: `kachelctl inspect qwen4` (architecture, layers, experts, native context, chat template, recommended sampling, license).

## 4. First start

- [ ] `kachelctl serve` (`default_model`, `qwen4` in the example). Show the command without running it: `kachelctl serve --dry-run`.
- [ ] It prints `ready after …s` once the model is loaded. The first load reads 36 GB from disk; later loads come from the page cache.
- [ ] Open **http://127.0.0.1:8642**, the built-in chat UI. Thinking is shown in a collapsible block.
- [ ] Quick test from a second terminal: `kachelctl ask "Write a haiku about VRAM"`. It prints the thinking (dimmed), the answer, tokens per second and how many MTP drafts were accepted.
- [ ] `kachelctl status`: model, context, speeds so far, VRAM.
- API for other tools: OpenAI-compatible at `http://127.0.0.1:8642/v1`, model name = the model id, any API key.
- Several models: `kachelctl serve --router` offers every downloaded model and loads the one a request names (`"model": "qwen4-agent"`, `kachelctl ask -m qwen4-agent`), one at a time (`[router] models_max` in `harness.toml`). Switching takes a few seconds once the files are in the page cache.
- Terminal chat without a server: `kachelctl run qwen4` (llama-cli with the same settings).
- Server in the background: `kachelctl start [model]` (returns once loaded), `kachelctl stop`, `kachelctl logs -f`. With idle sleep it can simply keep running; `kachelctl stats` shows what it has served (this session + all-time across restarts).
- SillyTavern or any other OpenAI-compatible frontend: Chat Completion → Custom (OpenAI-compatible) `http://127.0.0.1:8642/v1`, function calling on. Run it on another port than 8642.
- Agent harness (opencode, Hermes, …): `kachelctl start qwen4-agent`, base URL `http://127.0.0.1:8642/v1`, any API key; config example and limits in [docs/agents.md](docs/agents.md).
- Long documents you come back to: after the first question, `kachelctl slot save <name>`; later (also after a restart) `kachelctl slot restore <name>` and the same conversation continues without re-reading the document (13k tokens: 0.07 s instead of 5 s).
- Idle sleep is on (`sleep-idle-seconds = 900` in `harness.toml [args]`): after 15 minutes without requests the model is unloaded (VRAM 13.5 GB → 0.3 GB) and the GPU is free for other things. The next request takes ~7 s and starts with an empty prompt cache; `kachelctl slot save` a long context you want to keep. `kachelctl status` shows "sleeping".
- `kachelctl sleep`: the same without waiting for the timer, in place — the server stays up and the next request reloads the model. Single model: `POST /sleep`, which the build adds via `sleep.patch` (`harness.toml [builds.unsloth] patches`; the file ships in `examples/`). Router: `POST /models/unload`. Loading or busy servers are left alone.
- Stop: `Ctrl+C`.

## 5. Tune for speed (do once per model/quant)

Results so far: [docs/tuning/qwen4.md](docs/tuning/qwen4.md). The values in `models.toml` come from there.

Every measurement goes to `bench/<model>.jsonl` with the llama.cpp commit, the resolved args and the machine state (driver, CUDA package, governor, X3D mode, …), and is compared with the last comparable run. `kachelctl bench <model> --history` lists them. Commit the history with the config (in the config dir).

- `kachelctl bench [model]`: starts the model as `serve` would, measures prose and code generation (3 reps, fixed prompts), prompt speed on a ~4k-token text, prompt-cache reuse, MTP acceptance, load time and VRAM. About 1 minute per variant. Stop the server and close the browser first.
- `kachelctl bench qwen4 --sweep n-cpu-moe=29..33 --apply`: one server per value, the model as configured first as the baseline; a variant that does not load or crashes under load is reported as failed. `--apply` writes the winner into `models.toml` (only if it is more than 3% faster; comments are kept, review the diff and commit). Several `--sweep`s form a matrix, e.g. `--sweep ubatch-size=512,2048 --sweep batch-size=2048,4096`.
- `kachelctl quality [model]`: KL divergence against stored reference logits (`--kld`, ~1 min) and the prompt suite (`--prompts`, ~1–2 min). With `--set cache-type-k=q8_0 --set cache-type-v=q8_0` it checks a variant next to the control.
- `kachelctl bench --scenario cache` shows how many tokens a next turn, a regenerated answer, an edited message and a conversation switch re-process (prompt cache and checkpoints).
- A sweep value that contains commas needs `|` between values: `--sweep 'spec-type=draft-mtp|draft-mtp,ngram-mod'`. `--apply` only takes a variant that is not more than 5% slower on any workload.
- After `kachelctl build --update`: run `bench` and `quality` once. The control KLD then shows how much the new build changed the predictions (on the reference's own build it is the noise floor, 0).

Speed depends mostly on how many expert layers fit on the GPU. Without `n-cpu-moe`, `--fit` works this out at every start, keeping `fit_target_mib` (2048 in the example, `harness.toml`) free for the desktop. A pinned `n-cpu-moe` is faster when tuned, but leaves no automatic headroom.

- [ ] Optional, **before the first download**: `~/models` is on btrfs with zstd compression. GGUFs barely compress, and the n-gram table is read in small random pieces, so turn compression off for that folder (checksums stay on):
  ```fish
  btrfs property set ~/models compression none
  ```
- [ ] Close VRAM-heavy apps (browser hardware acceleration and games count). The desktop already uses about 1.3 GB.
- [ ] Try a setting for one start without editing anything: `kachelctl serve --set n-cpu-moe=28`, `--set n-cpu-moe=` (back to `--fit`), `--set ctx-size=65536`, `--set cache-type-k=q8_0`. Then measure with `kachelctl ask "..."` (same prompt each time) and `kachelctl status`.
- [ ] The split: `kachelctl bench qwen4 --sweep n-cpu-moe=,28..34:2` (the empty value is `--fit`). Too few CPU layers fail with out-of-memory; that is expected. Prompt batch: `--sweep ubatch-size=512,2048,4096`; threads: `--sweep threads=8,16`; context: `--sweep ctx-size=131072,262144 --sweep n-cpu-moe=31..39:2`.
- Things worth knowing (details and numbers in docs/tuning):
  - MTP (`spec-type = "draft-mtp"`): the model drafts tokens ahead with its built-in head; +32% prose, +41% code here.
  - Larger prompt batches (`ubatch-size = 2048`) send the CPU-held experts' weights to the GPU once per batch: prompt speed ×1.9.
  - `load-mode = "none"` (pinned RAM copy instead of mmap): prompt speed ×2.2.
  - KV cache: q8_0 for Qwen4 (half the VRAM of f16, the rest goes to `moe-cache-mib`). Its KLD of 0.03 is the noise floor of this model, see [docs/tuning/qwen4.md](docs/tuning/qwen4.md), 2026-12-17.
  - CPU pinning to the V-cache CCD (CPUs 0–7 + SMT 16–23): `cpu-mask = "0xFF"`, `cpu-strict = 1`, `threads = 8`. Measured: no gain over 16 threads.
- Optional (root): `sudo nvidia-smi -pm 1` (persistence mode) makes the GPU initialise faster at startup.

## 6. Uncensored models (optional)

Qwen4 comes with safety tuning. **Abliterated** models are community builds in which the "refusal direction" has been removed from the weights. They answer instead of refusing, with mostly the same intelligence (usually a little lower in benchmarks). They are not from Qwen, have no shared provenance, and can be more prone to errors. Use them for your own use and stay within the law.

- [ ] `kachelctl pull qwen4-abliterated-ud`: an abliterated Unsloth UD-Q4_K_M (Qwara) with 256k context and MTP, about 27% slower than `qwen4` (128k). Prompt suite and tool calls pass like qwen4; German answers occasionally contain a stray Chinese token (1 of 5 at temperature 1).
- `qwen4-abliterated-agent` (same files): 256k context and 2 parallel requests for agent harnesses.
- Other abliterated Qwen4 GGUFs on Hugging Face: orcarouter, satellitedown ("Heretic"), dmognie ("OBLITERATED"), Tvene88, Abiray. Search HF for `Qwen4-35B-A3B abliterated GGUF`. Before downloading, check that the repo comes from a known uploader.
- Often you don't need an abliterated model: with the normal model, a clear system prompt that sets the role/fiction (`kachelctl ask -s "..."`, or in the web UI settings) is enough for most creative and technical requests.

## 7. Add another model

1. Add an entry to `models.toml`, e.g. a smaller quant of the same model:
   ```toml
   [models.qwen4-q3]
   description = "qwen4 at UD-Q3_K_XL (31 GB): more on the GPU, slight quality loss"
   inherits = "qwen4"
   source = { hf = "unsloth/Qwen4-35B-A3B-GGUF", include = ["UD-Q3_K_XL/*"] }
   files = ["UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"]   # first shard; check the names in the repo
   ```
   For a different model, start without `inherits` and take the sampling values from the model card (`kachelctl inspect <file.gguf>` shows what the GGUF recommends). Args shared by a whole architecture go in `[families.<arch>.args]`.
2. `kachelctl pull qwen4-q3`, then `kachelctl check` (unknown flags, missing files, context vs. model).
3. Find the split: `kachelctl bench qwen4-q3 --sweep n-cpu-moe=,20..32:4 --apply` (the empty value is `--fit`), then narrow it down around the winner. `kachelctl quality qwen4-q3 --kld --reference qwen4` shows how far the smaller quant is from the bigger one.
4. `kachelctl serve qwen4-q3`

## 8. Tune the output (quality and style)

Server defaults come from `models.toml`. **Clients can override them per request**: the web UI has its own sampling settings (⚙), and so do OpenWebUI, IDE plugins and others. If you change `models.toml` and nothing happens, check the client first.

| arg | thinking (`qwen4`) | no thinking (per request) | effect |
|---|---|---|---|
| `temp` | 1.0 | 0.7 | randomness. Lower (0.3–0.6) for code, facts and extraction; higher for creative writing |
| `top-p` | 0.95 | 0.8 | only sample from the most likely tokens that together make up this probability |
| `top-k` | 20 | 20 | at most this many candidate tokens |
| `min-p` | 0.0 | 0.0 | drop tokens below this fraction of the top token's probability. 0.01–0.05 helps reduce nonsense at high temperatures |
| `presence-penalty` | 0.0 | 1.5 | discourages repeating topics/words. Raise to 0.5–1.5 if the model loops; too high makes the language strange |
| `repeat-penalty` | 1.0 | 1.0 | keep at 1.0 for Qwen (it hurts code) |

These are the values recommended by Unsloth/Qwen. Change one value at a time.

**Thinking:**
- [ ] `reasoning = "on"/"off"`: `qwen4` thinks first (better for maths, code and planning); `kachelctl ask --think off` (API: `reasoning_effort: "none"`) answers immediately.
  Per request: `kachelctl ask --think off "..."` (API: `"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": null}`; Qwen4's template rejects thinking off together with an effort level).
- [ ] `reasoning-effort = "low"|"high"|"xhigh"`: how much it thinks (`high` is the template default; `qwen4` uses `low`). Per request: `kachelctl ask --effort high "..."`.
- [ ] `reasoning-budget = 2048`: a hard limit on thinking tokens, if it thinks for too long on simple questions.
- Thinking off with sampling meant for thinking (temp 1.0) occasionally runs away; use `--temp 0.7 --top-p 0.8` for that.

**Workflow for tuning:**
- [ ] Gather 3–5 prompts that are typical for you (code question, writing, factual question, a long document).
- [ ] Run each with different settings, e.g. `kachelctl ask --temp 0.5 "..."`, `--min-p 0.03`, `--presence-penalty 0.5`. Per-request settings don't need a restart.
- [ ] Put whatever you liked into `models.toml`. An entry per use is fine: `qwen4-code` (`inherits = "qwen4"`, temp 0.6), `qwen4-writer` (temp 1.0, min-p 0.03, presence-penalty 0.5).
- [ ] Style and persona belong in the **system prompt** (web UI ⚙ → System Message, `kachelctl ask -s "..."`, or the API), not in sampling settings. Examples: "Answer in German", "Be concise, no preamble", "Format code only as diffs".
- Signs of a problem:
  - Endless repetition: raise `presence-penalty` or lower `temp`.
  - Answers that wander or go off-topic: lower `temp`, set `min-p` to 0.02.
  - Very long thinking: set a `reasoning-budget` or `reasoning-effort = "low"`.
  - Cut-off answers: the client's `max_tokens` is too small, or the context is full (`ask` says "cut off at max_tokens").

## 9. Troubleshooting

- **`unknown model architecture: qwen4exp`**: llama.cpp is too old. Run `kachelctl build --update`.
- **CUDA out of memory at startup**: raise `n-cpu-moe` by 1–2 (or try it first: `kachelctl serve --set n-cpu-moe=33`), or lower the context.
- **Very slow (< 5 tok/s)**: `kachelctl status` (is it the model you think, is VRAM full?), `kachelctl doctor` (does the build see the GPU?). Check that RAM isn't swapping.
- **nvcc complains about the gcc version** (`unsupported GNU version`; system gcc is 16): `sudo pacman -S gcc14`, set `host_compiler = "/usr/bin/g++-14"` in `harness.toml`, then `kachelctl build --force`.
- **A flag is rejected after an update**: llama.cpp renames flags from time to time. `kachelctl check` lists args the pinned build does not know; rename them in `models.toml`.
- **A model file changed or is corrupt**: `kachelctl check` compares against `kachel.lock`; `kachelctl pull <model>` re-fetches what does not match.
- **Reach it from other devices**: `host = "0.0.0.0"` and `api_key_file` in `harness.toml` (`serve` refuses a non-local host without a key), or, on a trusted LAN without a key, `allow_unauthenticated = true` plus a firewall rule (`sudo ufw allow in on eno1 to any port 8642 proto tcp`).
