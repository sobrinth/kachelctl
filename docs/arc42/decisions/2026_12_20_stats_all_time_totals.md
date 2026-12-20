# All-time usage stats accumulate by sampling, not on the request path

Status: accepted

## Context

`kachelctl status` shows tokens served, speeds and cache hits — but all from llama-server's `/metrics`, whose
counters reset with every server start (and the admission proxy's counters with every proxy start). The user
wants a bigger picture: all-time totals that survive restarts and crashes, in a dedicated view (`kachelctl
stats`; `status` stays the at-a-glance command).

The numbers have to come from somewhere. llama-server and the proxy already count what is needed —
`/metrics` has token, time and MoE-cache counters, `/admission` the request counters — but only since their
start. Counting on the request path instead (the proxy already tokenizes prompts for admission) would mean
parsing token usage out of every streaming response and persisting per request: exact, but it puts stats
machinery in the hot path.

## Decision Drivers

- *Count what was served* — tokens, time, cache hits, requests; the counters that exist, not a re-derivation.
- *Survive restarts and crashes* — the point of "all-time".
- *No hot-path changes* — the proxy forwards; stats must not make it slower or more complex.
- *Honest limits* — whatever the mechanism misses must be bounded and known, not silently wrong.

## Considered Options

- Count on the request path (proxy parses `usage` from responses, persists per request): exact and gapless,
  but hot-path work, and streamed `usage` is not guaranteed across API families.
- Snapshot on demand (`status`/`stats` diff current counters against a stored checkpoint): no background
  machinery, but every unobserved interval before a restart is lost — arbitrarily large.
- **Sample periodically and accumulate** (chosen): `serve` samples `/metrics` and `/admission` every 60 s and
  adds the deltas to a state file. The loss is bounded by one interval per restart or crash; the file is
  written atomically, so a crash mid-sample cannot corrupt it.

## Decision

- `serve` (single-model mode only) runs a sampler task: every 60 s it reads `/metrics` and `/admission`
  through the same client the CLI uses, diffs them against the stored baseline and accumulates the deltas.
  A counter that went backwards means a restart: the baseline drops (the new server's work counts from the
  next sample) and the restart is recorded. Counters the baseline does not know yet count from zero, which
  is exact because they were never counted before.
- State lives in `stats.json` in the state dir (`~/.local/state/kachelctl/`, XDG): accumulated totals, the
  baseline, first/last-restart/sample timestamps, restart count. Written atomically (temp + rename).
- Router mode is not sampled: the router does not aggregate `/metrics` from its model children. `stats`
  still shows stored totals and a live session.
- `kachelctl stats [--json]` shows the session (live) and all-time (stored + the uncounted remainder of
  the live session, so the numbers are current even between samples). `status` is unchanged.

## Consequences

- A stop or crash loses at most one sampling interval of counting (≤60 s of served tokens per event);
  nothing is ever double-counted (deltas are over a stored baseline, and the write is atomic).
- The stats file is machine state, not versioned config: it lives in the state dir next to the verified-hash
  cache, and `stats` regenerates nothing — it only reads.
- Per-model breakdowns (router mode) and a configurable interval are follow-ups; the format is versioned
  and forward-compatible (unknown fields are ignored).
- Reversing this ADR requires a new ADR.