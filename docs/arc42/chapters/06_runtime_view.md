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

## `kachelctl bench qwen4 --sweep n-cpu-moe=12..28:4,ubatch=512,2048`

Runs llama-bench over the matrix. Each result is appended to `bench/qwen4.jsonl` together with: build commit, full
argv, driver/CUDA, GPU power limit, free VRAM before the run, CPU governor and x3d mode, and kernel. `--apply` writes
the chosen value into `models.toml` (a reviewable diff, not hidden state).
