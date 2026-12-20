# Sleeping now is a build patch (`POST /sleep`), not stopping the unit

Status: accepted

## Context

`kachelctl sleep` should put the model to sleep now — the same state `sleep-idle-seconds` produces (model
unloaded, VRAM free, server up, the next request reloads it) — without waiting for the 15-minute timer. A
single-model llama-server has no way to be told: it enters its sleeping state only from the idle-timer loop
(PR #18228), and upstream has no endpoint to ask it otherwise (issue #24153, closed stale; a POC exists as a
gist). The first implementation of `sleep` (65c6144) stopped the background unit in single mode instead.

That is not sleeping: the process restarts, the prompt cache is cold, and the unit lifecycle (`start`/`stop`)
gets mixed with a state the server itself manages. The model runs on the `unsloth` build — a fork that does not
publish its merged tree in git, only release archives — so whatever fixes this has to apply to that tree too and
stay reproducible under the lock.

## Decision Drivers

- *Behave exactly like an automatic sleep*\
  Same end state, same wake-up; `sleep` is only a shortcut past the timer.
- *Deterministic*\
  Idempotent, refuses rather than guesses (loading, busy).
- *Reproducible builds*\
  The lock records what a build actually was, patches included.
- *Works for the build that runs the model*\
  The unsloth release-archive tree, not just the git checkout.

## Considered Options

- Stop the unit (shipped in 65c6144, rejected): needs no patch, but a restart is not a sleep.
- Wait for the idle timer (the status quo): right state, wrong latency.
- **Port the #24153 POC as a build patch** (chosen): a one-shot `req_sleep` flag in `server_queue` that the idle
  loop honours immediately (a request in flight still keeps the server awake), a `POST /sleep` route that sets
  it, and the wake-up clears the flag so the automatic sleep resumes. The POC's `server_context`/router-child
  parts no longer exist upstream and are not needed (the router keeps using `POST /models/unload`).
- Switch to router mode for the endpoint: admission is skipped there and single-model is the chosen default.

## Decision

- `harness.toml [builds.X] patches` lists patch files relative to the config dir. `build` applies them with
  `git apply -p1` after the worktree reset or archive extraction (both give a pristine source, so a patch that
  no longer applies fails the build instead of half-applying), hashes each file (sha256) into `kachel.lock` and
  the build's `build-info.toml`, and reuses an existing build only when commit, cmake flags and patches match.
- `sleep.patch` (repo `examples/`, copied into the config dir) is that port, adapted to current master and the
  unsloth tree; it applies cleanly to both.
- `kachelctl sleep`, single mode: `POST /sleep`, then poll `/props` for `is_sleeping` (≤30 s; a request in
  flight keeps the model awake). A build without the route (404/501) refuses with the build instructions — no
  stop fallback. Router mode: unload every loaded model (`POST /models/unload?wait=1`).

## Consequences

- Builds are no longer plain pinned commits; the lock says so (`patches` with sha256), and old locks without the
  field still parse.
- Changing a patch or the pinned commit means a full recompile (the source is reset or re-extracted anyway).
- If upstream merges the endpoint, the patch stops applying and the build fails; the fix is then to drop it from
  `patches`, after which the command finds the real route.
- Reversing this ADR requires a new ADR.