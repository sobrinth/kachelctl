# The live config lives outside the repo; the repo ships examples and built-in prompts

Status: accepted

## Context

Until 2026-12-18 the repo was also the config dir: `harness.toml`, `models.toml`, `kachel.lock` and `bench/` sat at
its root and `~/.config/kachelctl` was a symlink to it. That mixed one machine's state (CUDA paths, thread count,
pinned toolchain versions, measurement history) with the tool's source, and made the repo unfit to publish: everyone
who clones it would inherit, and conflict with, another machine's lock and history.

`prompts/` (the bench and quality workloads) was also read from the config dir, so moving the config would have
moved the workload with it.

## Decision Drivers

- *The tool is reusable, a config is not*\
  A lock pins one machine's toolchain; bench history only compares within one machine.
- *Comparable measurements*\
  Bench results are only compared within the same workload hash (`prompts_sha`); the workload should not depend on
  where the config lives.
- *Versioned config*\
  The config, lock and history are the only non-rebuildable state and must stay in git.

## Considered Options

- Keep the reference config at the repo root: no code change, but every clone starts with a foreign lock and history.
- One config dir per machine under `configs/` in the repo: keeps history public, but still mixes personal state into
  the tool's repo.
- **Config outside the repo, examples in it** (chosen).

## Decision

- The live config dir is `~/.config/kachelctl` (or `$KACHEL_CONFIG_DIR` / `--config-dir`; discovery from the cwd up
  still works). It holds `harness.toml`, `models.toml`, `kachel.lock` and `bench/`, and is versioned on its own (e.g.
  in a dotfiles repo). The repo ignores these files at its root.
- The repo ships `examples/harness.toml` and `examples/models.toml` (the reference machine's tuned config) as the
  starting point, and a snapshot of the reference machine's bench history in `docs/tuning/history/` as the evidence
  behind `docs/tuning`.
- The workload in `prompts/` is compiled into the binary. A `prompts/` dir in the config dir replaces it as a whole.
  The KLD corpus is built from the built-in documents plus llama.cpp sources, no longer from `docs/arc42`.
- `doctor` checks for a stale install against the repo the binary was built from (recorded at build time), not
  against the config dir.

## Consequences

- New users: `cp examples/*.toml ~/.config/kachelctl/`, adjust `harness.toml`, then `build` and `pull` write their own
  lock.
- Changing `prompts/` now means a reinstall and changes `prompts_sha` as before.
- Since the config lives apart from the tool, `harness.toml` and `models.toml` carry a top-level `version` (the config
  format, `config::CONFIG_VERSION`, 1 today). kachelctl knows the range it reads (`MIN_CONFIG_VERSION..=CONFIG_VERSION`)
  and checks it before parsing the rest, so a file for a newer kachelctl says "update kachelctl" instead of failing on
  its first unknown key. A missing `version` counts as 1; `check` warns about it. The lock keeps its own `version`,
  checked the same way. A format change that old files cannot be read with raises `CONFIG_VERSION`; reading old
  formats is kept by leaving `MIN_CONFIG_VERSION` where it is.
- The files in the config dir may be symlinks (e.g. into a dotfiles repo). kachelctl writes through them: `bench
  --apply` edits `models.toml` in place, and the lock's atomic save renames next to the file the link points to.
