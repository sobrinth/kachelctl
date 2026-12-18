# Using the local model from an agent harness

opencode, Hermes, Crush, aider or anything else that speaks the OpenAI chat API (or the Anthropic messages API) can
use the local server. First measured on 2026-12-15 (llama.cpp `fdbe49388`, Qwen4-35B-A3B UD-Q4_K_XL); later sections
name their own date and build.

## Start

```sh
kachelctl start qwen4-agent      # background; 2 parallel requests, 256k context shared between them
kachelctl stop                   # when done (idle sleep frees the GPU after 15 min anyway)
```

| setting | value |
|---|---|
| OpenAI base URL | `http://127.0.0.1:8642/v1` |
| Anthropic base URL | `http://127.0.0.1:8642` (`/v1/messages`) |
| API key | any string (a key is only checked if `server.api_key_file` is set) |
| model name | anything works on a single-model server; use the id (`qwen4-agent`) so the router (`serve --router`) can pick the model |
| context window | 262144 tokens, shared by both slots (tell the client, so it compacts in time; parallel requests are held by the admission coordinator, see below) |
| tool calls | yes, also several in one response (`parallel_tool_calls`) |
| reasoning | returned separately (`reasoning_content`, Anthropic `thinking` blocks); sending it back is optional |
| reasoning effort | `low` (default), `high`, `xhigh`, `none`; `minimal`/`medium` → low, `max` → xhigh (see below) |

`qwen4` (one slot, 128k) works too; with it, a second request waits for the first one (opencode runs title
generation and subagents next to the main loop).

### opencode

`~/.config/opencode/opencode.json` (tested with opencode 2.5.1):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "compaction": { "auto": true, "buffer": "15%", "keep": { "tokens": 15000 }, "background": false },
  "provider": {
    "kachel": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "kachelctl (local)",
      "options": { "baseURL": "http://127.0.0.1:8642/v1" },
      "models": {
        "qwen4-agent": {
          "name": "Qwen4 35B-A3B (local)",
          "tool_call": true,
          "reasoning": true,
          "limit": { "context": 262144, "output": 32768 }
        }
      }
    }
  },
  "model": "kachel/qwen4-agent"
}
```

`background: false` serializes compaction after the running step. It used to be required (2026-12-17: background
compaction sent a second full-context request next to the step and overflowed the shared KV pool, see below);
since the admission coordinator landed (2026-12-17,
[ADR](arc42/decisions/2026_12_17_kv_admission_coordinator.md)) the overflow is a held request, a clean 400 or a
retryable 429 — never a killed slot — so the setting is now about latency, not correctness.

`opencode run --auto "…"` runs one task non-interactively; `opencode` alone opens the TUI.

### Claude Code

A small shell wrapper (`claude-local [claude args]`, kept in the author's dotfiles) starts Claude Code against the
running server. It reads model id and context size from `/v1/models`, points every model alias and subagents at it
and sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS`. Tried with Claude Code 2.1.346 on
qwen4-abliterated-agent: one file-read task, correct, 5 s (2026-12-17).

## opencode, tried (2026-12-15)

On a scratch clone of this repo, `kachelctl start qwen4-agent`:

| task | result |
|---|---|
| "Where does kachelctl decide whether a bench variant may be applied with --apply?" | correct (function, both thresholds, file:line), 6 tool steps, 20 s |
| "Add a unit test for check_name in slot.rs, run cargo test and clippy, fix failures" | done unaided in 78 s: wrote an idiomatic test (returns `Result`, no unwrap), hit a compile error, fixed it, tests and clippy green (verified) |

Over both tasks the server reused 248k of 268k prompt tokens from the cache.

The first attempt crashed the server: CUDA out of memory on the first request (cuBLAS workspace), because the
desktop had grown to 2.4 GB VRAM and qwen4-agent at 128k peaked at 13.9 GB. Hence 96k at the time (256k since 2026-12-17), and
`kachelctl start` now restarts a crashed server (at most 3 times in 10 minutes).

## What was tested

A real agent loop (read-only tools `read`, `glob`, `grep`, `list`, `bash`, plus `edit`, `write`, `todowrite` on
offer) against this repository, with a 26 KB system prompt, streamed like opencode, over both APIs.

| concern | result |
|---|---|
| tool calls well-formed | ~70 calls over 16 agent runs, 0 invalid; streaming and non-streaming; OpenAI and Anthropic API |
| several calls in one response | yes (3 `read`s at once) |
| prompt cache in a tool loop | each step reprocesses only the new tool output (e.g. 229 new / 11029 cached tokens, 0.4 s), also when the client does not send reasoning back |
| long sessions | prompt processing ~2700 tok/s and generation 55-65 tok/s up to 100k tokens; a cold 100k-token session takes ~37 s |
| reasoning effort from the client | the Qwen4 template only knows low / high / xhigh / off and failed every request with `medium`, `minimal` or `max` (HTTP 400, OpenAI and Anthropic API); fixed with `effort_aliases` |
| thinking-off profile + effort from the client | a thinking-off profile (`qwen4-fast`, removed 2026-12-17) failed any request carrying an effort (HTTP 500); its aliases map every level to off |
| health checks vs idle sleep | `/health`, `/v1/models`, `/props`, `/metrics` do not keep the server awake; `/slots` does (so `kachelctl status` no longer reads it) |
| parallel requests | see below |

The tool-call checks are part of the prompt suite (`kachelctl quality --prompts`: `tools-parallel`,
`tools-nothink`), so a llama.cpp update that breaks the Qwen4 tool-call parser shows up there.

## Parallel requests

Slots share the speed rather than adding to it, and their KV and compute buffers take VRAM from the MoE cache.
Measured 2026-12-17 (Unsloth build, q8_0 KV, MoE cache):

| profile | 1 request (prose / code / edit tok/s, prompt) | two at once | peak VRAM |
|---|---|---|---|
| `qwen4`: 1 slot, 128k | 193 / 202 / 345, 2293 | second request waits | 15.4 GB |
| `qwen4-agent`: 2 slots, 256k | 129 / 122 / 287, 2260 | 170k + 52k sessions: 101 + 70 tok/s | 14.9 GB |
| `qwen4-abliterated-agent`: 2 slots, 256k (uncensored) | 131 / 125 / 307, 2342 | 170k + 52k sessions: 105 + 68 tok/s | 15.0 GB |

The two slots share one KV pool (`kv-unified`): one long session plus short side requests fit, two sessions both near
the limit do not — and since 2026-12-17 the admission coordinator mediates exactly that case: it counts every
gated request against the live pool, holds it (bounded) until it fits, and answers a genuine overflow with the
API's own 400/429 shapes instead of a 500 that kills a slot
([ADR](arc42/decisions/2026_12_17_kv_admission_coordinator.md)). Older layouts and their numbers:
[tuning log](tuning/qwen4.md).

## Compaction and the shared pool (2026-12-17)

Long opencode sessions against a 2-slot profile failed repeatedly with `Context size has been exceeded.` (HTTP 500;
the server kills a slot to free space). Cause: opencode's **background compaction** (on by default) starts the
summary ~60k tokens before the threshold and sends the whole conversation as a second full-context request while the
step request is still running. With `buffer = 25%` the threshold is 196,608, so at ~136,600 tokens the summary copy
(~137k) lands next to the step (~137k): 274k into a 256k pool. llama-server has no per-request slot pinning (it
picks the cache-similar slot among free ones, LRU otherwise), so the two requests just share the pool until it
overflows; opencode logs it as `background compaction failed … Context size has been exceeded`.

Client-side fix (still valid): `"compaction": { "background": false }` in opencode.json — compaction then runs in
the foreground at the next safe point, serialized after the step. The setting is global (the provider-level
`compaction` only takes `type: "summary" | "native"`). Trade-off: the session pauses while the summary is written.

The `buffer` was 25% during the incident (compaction at ~196k) as a safety margin against the shared pool. Since
the coordinator landed the margin is not needed: `buffer` back to the client default 15% (compaction at ~222k).
The floor is `limit.output` (32768 = 12.5%): below it the coordinator would clamp `max_tokens` to fit the pool and
truncate a long generation.

Server-side fix (2026-12-17, since makes the client-side one optional): the admission coordinator
([ADR](arc42/decisions/2026_12_17_kv_admission_coordinator.md)) counts each gated request exactly and, when it does
not fit the live pool, holds it in a FIFO queue until the running request frees space — bounded by
`server.proxy.hold_secs`, then a terminal 429 with `Retry-After`. A prompt that never fits (alone) gets the
endpoint's own overflow error (OpenAI-shaped 400 `context_length_exceeded`, Anthropic-shaped "prompt is too long").
The 500-that-kills-a-slot path is gone for gated traffic. What remains unmediated: requests to legacy paths
(no `/v1/` prefix) and router mode; and a client that ignores 400/429 semantics still sees its request fail —
just cleanly. For latency-sensitive 2-slot use, keep `parallel = 1` profiles or the client-side setting.

## Not tested

- Thinking level for agent quality: `low` keeps steps fast (most steps think < 100 characters). Whether `high` plans
  better on real tasks needs real tasks; a harness can send `reasoning_effort: "high"` per request.
- Hermes.
