# Runtime view

## `kachelctl serve qwen4` (single model, the default)

1. Load `harness.toml`, `models.toml` and `kachel.lock`. Resolve `qwen4`: architecture defaults, then `inherits`
   chain, then the entry itself, then `--set` overrides, then the policies (context, split).
2. Check that the build named by the model (default `stable`) exists at the locked commit, and that all files exist
   with the locked size. A cheap check on every start: size and mtime against a verified-hash cache. A full sha256
   is computed only at `pull`/`verify`.
3. Render the argv for llama-server, dropping flags that the binary does not know, with a warning. Log the full
   command.
4. With `[server.proxy]` enabled (the default config), start the admission coordinator on `server.port` and render
   llama-server on `internal_port` instead (see below).
5. Spawn llama-server as a child in its own process group (tokio `process_group` + `nix::killpg`), with stdout/stderr
   inherited.
6. Poll `GET /health` until 200, with a long timeout (minutes: a cold 36 GB load). Log the split that `--fit` chose
   (from the server log) and the VRAM used.
7. Send `sd_notify(READY=1)`. Outside systemd this does nothing.
8. Wait. SIGINT/SIGTERM is forwarded to the child, with a grace period, then SIGKILL. If the child exits, kachelctl
   exits with the child's code.

## Admission (single-model `serve`, `[server.proxy]`)

Per generation request (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`): count the prompt
exactly with llama-server's own count endpoints (Anthropic `tool_reference` parts become text markers first), read the
pool from `/slots` (only while requests wait, so an idle server still sleeps), then forward, hold in arrival order,
clamp `max_tokens`, or answer with the API's own context-overflow 400 or a 429 after `hold_secs`. Anything uncertain
is forwarded unchanged; every other path is passed through. `GET /admission` reports queue, pool and counters.
Details: [ADR](../decisions/2026_12_17_kv_admission_coordinator.md).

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
- treats `qwen4` and `qwen4-agent` as **different processes**. Switching between them is a full reload, so variants
  that differ only in sampling or thinking are better used as per-request parameters
  (`chat_template_kwargs.enable_thinking`, `reasoning_effort`, `temperature`).

## `kachelctl run [model] [--set k=v] [-- llama-cli args]`

The same preparation as `serve` (shared `launch` module), rendered for llama-cli. Server-only args (`metrics`,
`cors-origins`, …) are dropped quietly; args neither binary knows produce a warning. A warning if another llama
process holds VRAM. kachelctl then `exec`s llama-cli, so the terminal and the exit code belong to it.

## `kachelctl status`

`GET /health` (up / loading / down, exit 3 when down), `/props` (model, context, build; the model path is compared
with `kachel.lock`; sleeping), `/models` (router: per-model state), `/metrics` (busy slots, tokens served, prompt and
generation tok/s, cache hits, MTP draft acceptance), the coordinator's `/admission` (queue, pool), and VRAM per GPU
with the llama processes from NVML. Not `/slots`: llama-server counts it as activity, so polling would keep the model
from sleeping.

## `kachelctl stats`

What the server has served: the current session (live `/metrics`, `/admission`) and all-time totals across restarts.
The all-time numbers accumulate in `stats.json` in the state dir: `serve` samples `/metrics` and `/admission` every
60 s and adds the deltas, so a restart or crash loses at most one interval of counting (the file is written
atomically; a restart seen between samples drops the baseline). Router mode is not sampled (the router does not
aggregate `/metrics`); the command still shows stored totals and the live session
([ADR](../decisions/2026_12_20_stats_all_time_totals.md)).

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
   the shared checkout's current `HEAD` is pinned (`from = "checkout"`). Builds with `releases` use a GitHub release
   instead (`--ref <release tag>`, `--update` = newest) and build its source archive, checked against the locked sha256.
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
4. Append each record to `bench/qwen4.jsonl` in the config dir (build commit, file hashes, resolved args; kernel, driver, CUDA package,
   power limit, free VRAM, governor/EPP, X3D mode) and print it with the delta to the last comparable record and what
   changed since then.
5. `--apply`: if the best variant beats the baseline by more than 3% and is no more than 5% slower on any workload,
   write its sweep values into `models.toml`
   (toml_edit, comments kept), reload the config and check that the model now resolves to the measured args;
   otherwise restore the file.

## `kachelctl bench qwen4 --scenario cache`

Instead of speed workloads, six requests with ~13.6k-token documents (thinking off, short answers): a cold document,
the next turn, a regenerated answer, an edited first message, another conversation, back to the first. Each step
records how many prompt tokens the server processed again (`timings.prompt_n`) and how many it reused
(`cache_n`): what checkpoints, the slot and the RAM prompt cache save.

## `kachelctl start qwen4-agent` / `stop`

`start` refuses if the unit is already active or the port is taken, resolves the model (config errors show here,
not in the journal), then runs `systemd-run --user --unit kachelctl-serve --property=Type=notify ... kachelctl serve
qwen4-agent` with the config dir as working directory and `KACHEL_CONFIG_DIR`. systemd-run waits for the start job:
the supervisor's `READY=1` after `/health` (≈7 s), or the process exiting (then `start` prints the last 25 log lines).
`stop` sends SIGTERM to the supervisor (`KillMode=mixed`), which stops llama-server's process group as on Ctrl+C.
`status` shows the unit and what it runs.

## `kachelctl slot save docs` / `restore docs`

`serve` starts llama-server with `--slot-save-path ~/.local/state/kachelctl/slots` (harness `server.slots`).
`slot save` reads the served model from `/props`, calls `POST /slots/0?action=save` and writes `<name>.toml` (model,
model file, build, tokens) next to the state file; `slot restore` refuses a state saved with another model file and
warns on another build. Single-model servers only.

## `kachelctl quality qwen4 [--set cache-type-k=q8_0 --set cache-type-v=q8_0]`

1. KLD: find reference logits for the reference model's file sha, corpus and chunking (metadata sidecar next to the
   logits), preferably from the current build; compute them if there are none (`--kl-divergence-base`).
2. Run llama-perplexity `--kl-divergence` for the control and the variant, with the model's args minus server-only
   and MTP flags; parse the summary (mean / 99% KLD, same top token, PPL ratio). About 20 s per pass here.
3. Prompts: start a server, send the suite, grade, save the answers as markdown, list verdict flips.
4. Append `kld` and `prompts` records to `bench/qwen4.jsonl` in the config dir.
