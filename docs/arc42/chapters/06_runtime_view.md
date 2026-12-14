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

## `kachelctl build --update`

1. `git fetch`, move to `origin/master` (or `--ref`/`--pr`), and note the commit.
2. `cmake --fresh` with the flags from `harness.toml` (`GGML_CUDA`, `CMAKE_CUDA_ARCHITECTURES=120`, `GGML_NATIVE`, …)
   into `~/.local/share/kachelctl/builds/<name>-<commit>/`.
3. Record the commit, flags, nvcc, gcc and driver versions in the lock. Refresh the known-flags cache from
   `--completion-bash`.
4. Run `check`. Flags that disappeared in the new build are reported before the next `serve`.

## `kachelctl bench qwen4 --sweep n-cpu-moe=12..28:4,ubatch=512,2048`

Runs llama-bench over the matrix. Each result is appended to `bench/qwen4.jsonl` together with: build commit, full
argv, driver/CUDA, GPU power limit, free VRAM before the run, CPU governor and x3d mode, and kernel. `--apply` writes
the chosen value into `models.toml` (a reviewable diff, not hidden state).
