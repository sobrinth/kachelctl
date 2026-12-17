# Thin orchestrator: no in-process bindings, no API proxy

Status: accepted (the no-proxy decision superseded by [2026_12_17_kv_admission_coordinator](2026_12_17_kv_admission_coordinator.md); no-bindings stands)

## Context

A Rust harness could integrate llama.cpp in three ways: link it via bindings and serve requests itself; sit in front
of llama-server as a proxy; or configure and supervise llama.cpp's binaries.

## Decision Drivers

- *Keep llama-server's features*: web UI, OpenAI/Anthropic API, router, speculative decoding. They evolve weekly.
- *Low maintenance*: the harness must not break on every llama.cpp update.
- *Stable client endpoint*: clients (Hermes, agents) should talk to a well-tested server.

## Considered Options

- **Bindings** (`llama-cpp-2`): full control, but the bindings lag upstream and do not follow semver, every update means
  a CUDA rebuild through a `-sys` crate, and the server would have to be rewritten.
- **Proxy** in front of llama-server: request logs, model swapping, auth. This duplicates the llama.cpp router, adds
  latency and failure modes, and has to track API changes (llamastash and llama-swap do this).
- **Supervisor of binaries**: render config into flags, spawn, health-check, observe.

## Decision

kachelctl builds, configures, starts, supervises and measures llama.cpp binaries. Clients talk to llama-server
directly on port 8642. Multi-model routing uses llama-server's router mode, not our own.

## Consequences

- Per-request logging and statistics come only from llama-server (`/metrics`, `/slots`, logs), not from kachelctl.
- A proxy can still be added later as a separate component if a concrete need appears. This ADR would then be
  superseded.
