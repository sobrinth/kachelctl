# Using the local model from an agent harness

opencode, Hermes, Crush, aider or anything else that speaks the OpenAI chat API (or the Anthropic messages API) can
use the local server. Measured on 2026-12-15, llama.cpp `fdbe49388`, Qwen4-35B-A3B UD-Q4_K_XL.

## Start

```sh
kachelctl start qwen4-agent      # background; 2 parallel requests, 96k context shared between them
kachelctl stop                   # when done (idle sleep frees the GPU after 15 min anyway)
```

| setting | value |
|---|---|
| OpenAI base URL | `http://127.0.0.1:8642/v1` |
| Anthropic base URL | `http://127.0.0.1:8642` (`/v1/messages`) |
| API key | any string (a key is only checked if `server.api_key_file` is set) |
| model name | anything works on a single-model server; use the id (`qwen4-agent`) so the router (`serve --router`) can pick the model |
| context window | 98304 tokens, shared by both slots (tell the client, so it compacts in time) |
| tool calls | yes, also several in one response (`parallel_tool_calls`) |
| reasoning | returned separately (`reasoning_content`, Anthropic `thinking` blocks); sending it back is optional |
| reasoning effort | `low` (default), `high`, `xhigh`, `none`; `minimal`/`medium` → low, `max` → xhigh (see below) |

`qwen4` (one slot, 128k) works too; with it, a second request waits for the first one (opencode runs title
generation and subagents next to the main loop). Single-request speed is the same.

### opencode

`~/.config/opencode/opencode.json` (in use with opencode 2.5.1, CachyOS package):

```json
{
  "$schema": "https://opencode.ai/config.json",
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
          "limit": { "context": 98304, "output": 32768 }
        }
      }
    }
  },
  "model": "kachel/qwen4-agent"
}
```

`opencode run --auto "…"` runs one task non-interactively; `opencode` alone opens the TUI.

## opencode, tried (2026-12-15)

On a scratch clone of this repo, `kachelctl start qwen4-agent`:

| task | result |
|---|---|
| "Where does kachelctl decide whether a bench variant may be applied with --apply?" | correct (function, both thresholds, file:line), 6 tool steps, 20 s |
| "Add a unit test for check_name in slot.rs, run cargo test and clippy, fix failures" | done unaided in 78 s: wrote an idiomatic test (returns `Result`, no unwrap), hit a compile error, fixed it, tests and clippy green (verified) |

Over both tasks the server reused 248k of 268k prompt tokens from the cache.

The first attempt crashed the server: CUDA out of memory on the first request (cuBLAS workspace), because the
desktop had grown to 2.4 GB VRAM and qwen4-agent at 128k peaked at 13.9 GB. Hence 96k (below), and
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
| thinking-off profile + effort from the client | `qwen4-fast` failed any request carrying an effort (HTTP 500); its aliases map every level to off |
| health checks vs idle sleep | `/health`, `/v1/models`, `/props`, `/metrics` do not keep the server awake; `/slots` does (so `kachelctl status` no longer reads it) |
| parallel requests | see below |

The tool-call checks are part of the prompt suite (`kachelctl quality --prompts`: `tools-parallel`,
`tools-nothink`), so a llama.cpp update that breaks the Qwen4 tool-call parser shows up there.

## Parallel requests

> Numbers below are from before 2026-12-17 (f16 KV, no MoE cache). Current ones: [tuning log](tuning/qwen4.md).

Extra slots need VRAM for their compute buffers; with the 128k f16 KV cache they only fit with more MoE layers on
the CPU. Throughput is bound by the CPU-side experts, so slots share the speed rather than adding to it.

| setup | 1 request (prose / code / edit tok/s, prompt) | concurrent | peak VRAM |
|---|---|---|---|
| `qwen4`: 1 slot, 128k, n-cpu-moe 31 | 61 / 72 / 212, 2549 | second request waits | 13.5 GB |
| 2 slots, 128k, n-cpu-moe 31 | out of VRAM under concurrent load | | |
| 2 slots, 128k, n-cpu-moe 32 | 59 / 69 / 208, 2390 | 2 × 37 tok/s | 13.9 GB: crashed once the desktop used 2.4 GB |
| **`qwen4-agent`: 2 slots, 96k, n-cpu-moe 31** | 63 tok/s prose | 39 + 36 tok/s | 13.1 GB |
| 4 slots, 128k, n-cpu-moe 35 | 54 tok/s single | 4 × 20 = 74 tok/s | 13.9 GB |
| `qwen4-abliterated-agent`: 2 slots, 256k, n-cpu-moe 40 + 2 GiB MoE expert cache (uncensored) | 82 / 82 / 194, 2206 | 170k + 52k sessions: 18 + 46 tok/s while the second prompt is read | 15.1 GB (desktop included) |

f16 KV costs 1.3 GB per 32k tokens, about two MoE layers' worth, so a smaller context is the cheaper way to make
room than moving experts to the CPU. Two slots share one 96k KV pool (`kv-unified`): one long session plus short
side requests fit, two sessions both near 96k do not.

## Not tested

- Thinking level for agent quality: `low` keeps steps fast (most steps think < 100 characters). Whether `high` plans
  better on real tasks needs real tasks; a harness can send `reasoning_effort: "high"` per request.
- Hermes; long interactive opencode sessions (compaction at the 96k limit).
