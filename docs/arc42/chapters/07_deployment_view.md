# Deployment view

## Single host

```
workstation (CachyOS, RTX 5070 Ti, 128 GB RAM)
│
├── user session (dsb)
│   ├── kachelctl serve            foreground today; later systemd --user unit
│   │   └── llama-server :8642     bound to 127.0.0.1
│   │       └── (router mode) llama-server children on internal ports
│   └── clients: browser, Hermes, agents → http://127.0.0.1:8642
│
├── /home (btrfs on LUKS, compress=zstd:1)
│   ├── ~/Projects/local-llm       repo
│   ├── ~/models                   compression=none (set 2026-12-14), not backed up
│   ├── ~/.local/src/llama.cpp     checkout, not backed up
│   └── ~/.local/share/kachelctl   builds per commit, not backed up
└── / (snapper snapshots of root only; /home is not snapshotted)
```

## Network

- **Default:** `127.0.0.1:8642`, no API key needed.
- **LAN or other devices:** bind `0.0.0.0` **only together with** `api_key` in `harness.toml`. *Unverified:* whether
  `--api-key` also protects `/metrics` and `/slots`. Test this before exposing them.
- **Remote** (e.g. estera or other hosts): out of scope. If ever needed, put it behind the existing Traefik with auth
  instead of exposing llama-server directly.

## Backups

The system backup is restic (`restic-backup.timer`, daily, to Infomaniak Swiss Backup, `--exclude-caches`). Its path
list (`/etc/restic/paths`) is deliberately small: irreplaceable or hard-to-rebuild data only.

| Data | Backed up? | Recovery |
|---|---|---|
| `~/models` (tens to hundreds of GB) | **no, intended** | `kachelctl pull` re-downloads exactly the locked revisions, verified by sha256 |
| llama.cpp checkout and builds | no, intended | `kachelctl build` rebuilds the locked commit |
| **this repo** (config, lock, bench history, docs) | **not yet** | **needs a remote (preferred) or a restic path; see open point below** |
| generated state (`~/.local/state/kachelctl`) | no | regenerated |

The repo is small and the only non-rebuildable part. It should get a git remote (private GitHub repo, matching the
other projects), or be added to `/etc/restic/paths`.

## systemd

**Background on demand (done):** `kachelctl start [model]` runs the same `kachelctl serve` as a transient user unit
(`systemd-run --user --unit kachelctl-serve`, `Type=notify`, `KillMode=mixed`, `--collect`). It returns once the
supervisor sends READY and prints the journal tail if the start fails; `kachelctl stop` = `systemctl --user stop`,
`kachelctl logs [-f]` = journald. No PID files, no self-daemonizing (supervisor ADR). The unit lives as long as the
user session.

**Start at login (later):** `kachelctl service install` writes a persistent user unit, but does not enable it:

```ini
[Service]
Type=notify
ExecStart=%h/.cargo/bin/kachelctl serve
Restart=on-failure
TimeoutStartSec=600          # cold model loads take minutes
# optional containment, so a huge mmap'd MoE model cannot starve the desktop:
# MemoryHigh=100G
# MemoryMax=115G
```
