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
