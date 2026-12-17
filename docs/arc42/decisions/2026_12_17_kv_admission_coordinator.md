# KV admission coordinator: bounded-hold proxy in front of llama-server

Status: accepted

## Context

The agent profiles run `parallel = 2, kv-unified = true` on a 256k context: two slots share one unified KV
pool, and each slot is told it owns the whole pool (`/slots`: both `n_ctx = 262144`). There is no admission
control and no per-slot reservation, so two growing requests just share the pool until it fills;
`llama_decode` then fails and the server answers HTTP 500 "Context size has been exceeded." and kills a
slot (llama.cpp `server-context.cpp:4706`). Clients retry a request that cannot fit while the other slot
holds its context, and get stuck (opencode v2.5.1 retries 5xx for ~84 s before surfacing it).

2026-12-17 incident (docs/agents.md, "Compaction and the shared pool"): opencode's background compaction
sent a ~137k copy next to a ~137k step request — 274k into a 256k pool. The client-side fix
(`compaction.background = false`) serializes opencode's own compaction but does not cover two sessions
near the limit or a subagent growing into the headroom.

The alternatives are bounded by evidence:

- **Bigger pool**: closed. The 256k agent profile peaks at 15.1 GB of 15879 MiB (2070 MiB free, measured
  2026-12-17), and the tuning log measured the KV ceiling directly (docs/tuning/qwen4.md:81-90): 512k
  needs ~12.5 GB of f16 KV alone, q8_0 halves that but the profile still does not fit with the MoE cache.
- **Static per-slot cap** (`--kv-unified-per-slot`, present in both builds): caps every session at
  pool/parallel. Real sessions reach ~170k (docs/tuning), so a 128k cap forces much earlier compaction
  and breaks the long-document case.
- **`parallel = 1`**: full context and no overflow, but loses the 2-way concurrency the profiles exist for.
- **Exact token counts are available without a patch**: `POST /v1/chat/completions/input_tokens`,
  `/v1/responses/input_tokens` and `/v1/messages/count_tokens` return the exact prompt-token count (the
  same `tokenize_chat_prompt` path inference uses; template + special tokens included), `/tokenize`
  counts raw text, and `/slots` reports per-slot `n_ctx`, `n_prompt_tokens` and `next_token[0].n_decoded`
  (`server-context.cpp:842`). A coordinator can therefore admit on exact numbers, guess nothing, and the
  unsloth build stays unpatched.

The thin-orchestrator ADR (2026_12_14_thin_orchestrator_no_bindings_no_proxy) chose no proxy but allowed
one "if a concrete need appears": this is that need.

## Decision Drivers

- *No slot-killing 500s*\
  The top priority: random HTTP 500s that kill a slot and stick clients are worse than waiting.
- *Client-agnostic*\
  Mirror the official OpenAI/Anthropic contracts (throttle vs context-overflow); opencode, claude-code
  and any compatible client work without special logic.
- *No llama.cpp patch*\
  The unsloth fork is rebuilt weekly; a patch would be maintained forever.
- *Idle sleep keeps working*\
  `sleep-idle-seconds = 900`; the coordinator must not poll the server while idle (docs/agents.md:94).

## Considered Options

- **Bigger pool**: VRAM ceiling is measured; closed.
- **Static `--kv-unified-per-slot` cap**: no overflow, but caps sessions at 128k < real 170k.
- **`parallel = 1`**: full context, no concurrency.
- **Coordinator that only rejects (429)**: client retry budgets are finite (opencode ~84 s); a blocker
  longer than that turns into a retry storm and then a failure — the 500 problem in another shape.
- **Coordinator with a bounded server-side hold (chosen)**: hold the request and forward it when the
  pool frees, like llama-server's own slot deferral (`server-context.cpp:3060`); a terminal signal only
  when the hold bound is exceeded.

## Decision

`kachelctl serve` (single-model mode) runs a coordinating proxy in-process: it takes `server.port`
(8642), renders llama-server on `server.proxy.internal_port` (8643), supervises it as before (readiness
on the internal `/health`), and forwards everything transparently — clients, `kachelctl status|ask|slot`
and the web UI keep working on 8642.

Gated endpoints (POST `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`):

1. **Exact count** through llama-server itself: `/v1/chat/completions/input_tokens` (and
   `/v1/responses/input_tokens`, `/v1/messages/count_tokens`) for chat-shaped bodies, `/tokenize` for
   raw `/v1/completions` prompts. Counting errors fail open (forward uncounted; today's behaviour).
   Anthropic bodies are sanitized before counting: `tool_reference` content parts (claude-code's
   WebSearch/WebFetch result references) are no type the llama.cpp chat templates know — rendering
   raises, so both the count and the completion 500'd (incident 2026-12-17, one block in a session
   history) — they become text markers, and the count and the forwarded request see one body.
2. **Pool usage at admission only**: `used = Σ(n_prompt_tokens + n_decoded)` over the slots that are
   `is_processing`, `pool = n_ctx`, `free = pool − used`, capped by the coordinator's own in-flight
   reservations (`min(slots_free, pool − tracked)`) to close the forward-to-visible race. `/slots` is
   read only while requests wait, so an idle server still sleeps. An idle slot keeps its last task's
   tokens for cache hits — that state is evictable, so it is free space, not usage: counting it made a
   held request 429 forever after the request it waited for had finished (first live run, 2026-12-17;
   only a server restart cleared the phantom usage).
3. **Admission** with `need = prompt + reserve`, `reserve` = the client's `max_tokens`, or
   `reserve_tokens` when absent (clamped to `reserve_cap_tokens`):
   - `prompt ≥ pool` → terminal context-overflow error (the client compacts; retrying cannot help);
   - `need ≤ free` → forward;
   - `need > free` but fits an empty pool → transient: hold FIFO (arrival order), poll `/slots`,
     forward when room frees; past `hold_secs` → terminal 429;
   - `prompt + reserve > pool ≥ prompt` → clamp the forwarded `max_tokens` to `pool − prompt − slack`
     (mirrors Anthropic's reduced-`max_tokens` behaviour; guarantees a slot cannot overflow
     mid-generation); if the remainder is below `MIN_RESERVE` → terminal overflow.
4. **Terminal signals mirror the official APIs on their own endpoint** (no client-specific logic):
   OpenAI-shaped 400 `context_length_exceeded` / 429 `rate_limit_exceeded` (+ small `Retry-After`,
   `x-should-retry: true` — opencode reads the header and hangs on large `Retry-After`, #57049);
   Anthropic-shaped 400 `invalid_request_error` "prompt is too long: N tokens > M maximum" / 429
   `rate_limit_error`. claude-code auto-compacts on the former, retries with backoff on the latter.
5. **Fail open** on any uncertainty (counting failure, `/slots` failing repeatedly — sleep or dead
   server, unparseable body, oversized non-chat prompts): forward unchanged. Worst case is today's
   behaviour, never a new failure mode.
6. **Router mode is not admitted in v1** (per-model pools); the proxy is skipped there, logged.
7. **`GET /admission` is a coordinator-owned endpoint**: never forwarded (llama-server has no such
   route), answered by the admission loop itself from its own state (`Cmd::Stats`) without touching
   llama-server — so `kachelctl status` polling cannot wake a sleeping model. Reports the live queue
   and in-flight reservations, the last pool snapshot (with its age, honestly), the hold policy, and
   the decision counters since start; 503 while the loop is shutting down.

## Consequences

- Supersedes the no-proxy decision of 2026_12_14_thin_orchestrator_no_bindings_no_proxy (its
  no-bindings decision stands). Reversing this ADR requires a new one.
- llama-server moves to an internal port; everything client-facing is unchanged (transparent forwarding,
  `client.rs` keeps `server.port`).
- The `compaction.background = false` workaround becomes unnecessary (kept: harmless, less contention).
- kachelctl is now in the request path: a coordinator fault delays requests. Mitigation: fail open
  everywhere; only the four gated endpoints are intercepted (plus the coordinator's own `GET
  /admission`, which has no upstream and 503s when the loop is gone); everything else is a
  byte-for-byte forward.
- Maintenance: the `/slots` shape and the count endpoints are llama-server internals; `kachelctl check`
  and the quality suite should probe them after llama.cpp updates.
- Follow-ups: Anthropic's `stop_reason: "model_context_window_exceeded"` nuance (accept-and-truncate);
  a per-slot growth cap as defence in depth; router-mode admission; gating the legacy `/chat/completions`
  and `/completions` paths if a client appears.