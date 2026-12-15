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
