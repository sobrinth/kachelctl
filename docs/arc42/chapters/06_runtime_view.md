# Runtime view

## `kachelctl serve qwen4` (single model, the default)

1. Load `harness.toml`, `models.toml` and `kachel.lock`. Resolve `qwen4`: architecture defaults, then `inherits`
   chain, then the entry itself, then CLI overrides.
2. Check that the build named by the model (default `stable`) exists at the locked commit, and that all files exist
   with the locked size. A cheap check on every start: size and mtime against a verified-hash cache. A full sha256
   is computed only at `pull`/`verify`.
3. Render the argv for llama-server, dropping flags that the binary does not know, with a warning. Log the full
   command.
4. Spawn llama-server as a child in its own process group (`process-wrap`), with stdout/stderr forwarded to the log.
5. Poll `GET /health` until 200, with a long timeout (minutes: a cold 36 GB load). Log the split that `--fit` chose
   (from the server log) and the VRAM used.
6. Send `sd_notify(READY=1)`. Outside systemd this does nothing.
7. Wait. SIGINT/SIGTERM is forwarded to the child, with a grace period, then SIGKILL. If the child exits, kachelctl
   exits with the child's code.

## `kachelctl serve --router`

Like the above, except that step 3 renders all models into a router preset INI
(`~/.local/state/kachelctl/models.ini`, with `[*]` holding the defaults) and starts
`llama-server --models-preset … --models-max N`. llama-server then:

- starts one child llama-server per model on an internal port when a request names that model (`"model": "qwen4"`);
- unloads least recently used idle models when `--models-max` or `--models-memory-margin` require it;
- treats `qwen4` and `qwen4-fast` as **different processes**. Switching between them is a full reload, so variants
  that differ only in sampling or thinking are better used as per-request parameters
  (`chat_template_kwargs.enable_thinking`, `reasoning_effort`, `temperature`).

## `kachelctl pull qwen4`

1. Resolve the model's `source` (repo, include globs) and the locked revision. Without a lock entry, or with
   `--update`: query `/api/models/<repo>/revision/main` and take its sha.
2. List the files at that revision with their LFS sha256 and size.
3. Download the missing or mismatching files into `~/models/<org>/<repo>/…` (resumable).
4. Verify sha256 and write or confirm the lock entries.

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
