# Deployment view

## Single host

```
workstation (reference: RTX 5070 Ti 16 GB, 128 GB RAM, Arch-based Linux)
│
├── user session
│   ├── kachelctl serve            foreground, or a transient systemd --user unit (`kachelctl start`)
│   │   ├── admission coordinator :8642   bound to 127.0.0.1 ([server.proxy])
│   │   └── llama-server :8643     internal port
│   │       └── (router mode) llama-server children on internal ports
│   └── clients: browser, agent harnesses → http://127.0.0.1:8642
│
└── home directory
    ├── ~/.config/kachelctl        the live config: harness.toml, models.toml, kachel.lock, bench/ history
    ├── <clone of this repo>       kachelctl source, examples/, docs
    ├── ~/models                   model files (on btrfs: compression off), not backed up
    ├── ~/.local/src/llama.cpp     checkout, not backed up
    └── ~/.local/share/kachelctl   builds per commit, not backed up
```

## Network

- **Default:** `127.0.0.1:8642`, no API key needed.
- **LAN or other devices:** bind `0.0.0.0` together with `api_key_file` in `harness.toml`, or, on a trusted LAN,
  with `allow_unauthenticated = true` plus a firewall rule limiting the port to one interface, e.g.
  `ufw allow in on eno1 to any port 8642 proto tcp` (`serve` refuses if neither is set). The internal llama-server port
  stays on loopback. *Unverified:* whether `--api-key` also protects `/metrics` and `/slots`. Test this before exposing them.
- **Remote:** out of scope. If ever needed, put it behind a reverse proxy with auth instead of exposing llama-server
  directly.

## Backups

| Data | Backed up? | Recovery |
|---|---|---|
| `~/models` (tens to hundreds of GB) | **no, intended** | `kachelctl pull` re-downloads exactly the locked revisions, verified by sha256 |
| llama.cpp checkout and builds | no, intended | `kachelctl build` rebuilds the locked commit |
| **the config dir** (config, lock, bench history) | **yes** | the only non-rebuildable part: keep it in git (e.g. a dotfiles repo) |
| generated state (`~/.local/state/kachelctl`) | no | regenerated |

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
