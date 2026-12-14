# Autotune report: qwen4 (2026-12-14T23:34:17+01:00)

## Context

| key | value |
|---|---|
| profile | qwen4 |
| date | 2026-12-14T23:34:17+01:00 |
| model | /home/dsb/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf |
| llama | version: 1.1.1-dev (build 13314, commit 1c67757a4) |
| driver | 620.85.02 |
| vram_free | 14496 MiB |
| power_limit | 300.00 W |
| governor | powersave |
| epp | balance_performance |
| x3d_mode | frequency |
| kernel | 7.3.8-1-cachyos |
| reps | 3 |

## Stage 1: GPU/CPU split × prompt batch (llama-bench, depth 0)

| n-cpu-moe | ubatch | tg tok/s | pp tok/s |
|---|---|---|---|

## Stage 3: real server (context allocated, speed prompt)

| variant | tg prose tok/s | tg code tok/s | pp tok/s (long) | prompt tok | 2nd run prompt tok | MTP accept |
|---|---|---|---|---|---|---|
| ctx65536-f16-n24 | failed to start |  |  |  |  |  |
| ctx65536-f16-n25 | crashed under load |  |  |  |  |  |
| ctx65536-f16-n26 | 70.7 ± 0.7 | 78.3 ± 0.4 | 2996 | 4131 | 4 | 69% |
| ctx65536-q8_0-n22 | failed to start |  |  |  |  |  |
| ctx65536-q8_0-n23 | failed to start |  |  |  |  |  |
| ctx65536-q8_0-n24 | crashed under load |  |  |  |  |  |
| ctx65536-q8_0-n25 | 77.2 ± 0.6 | 90.6 ± 0.7 | 3054 | 4131 | 4 | 77% |
| ctx131072-f16-n27 | failed to start |  |  |  |  |  |
| ctx131072-f16-n28 | failed to start |  |  |  |  |  |
| ctx131072-f16-n29 | crashed under load |  |  |  |  |  |
| ctx131072-f16-n30 | 64.0 ± 0.1 | 73.4 ± 0.4 | 2763 | 4131 | 4 | 69% |
| ctx131072-q8_0-n24 | failed to start |  |  |  |  |  |
| ctx131072-q8_0-n25 | failed to start |  |  |  |  |  |
| ctx131072-q8_0-n26 | crashed under load |  |  |  |  |  |
| ctx131072-q8_0-n27 | 70.9 ± 0.1 | 82.9 ± 0.6 | 2926 | 4131 | 4 | 74% |
| ctx262144-f16-n34 | failed to start |  |  |  |  |  |
| ctx262144-f16-n35 | failed to start |  |  |  |  |  |
| ctx262144-f16-n36 | failed to start |  |  |  |  |  |
| ctx262144-f16-n37 | 56.8 ± 0.3 | 65.2 ± 0.1 | 2417 | 4131 | 4 | 75% |
| ctx262144-q8_0-n28 | failed to start |  |  |  |  |  |
| ctx262144-q8_0-n29 | failed to start |  |  |  |  |  |
| ctx262144-q8_0-n30 | failed to start |  |  |  |  |  |
| ctx262144-q8_0-n31 | crashed under load |  |  |  |  |  |
| ctx262144-q8_0-n32 | crashed under load |  |  |  |  |  |
| ctx262144-q8_0-n33 | 61.9 ± 0.6 | 68.9 ± 0.4 | 2585 | 4131 | 4 | 74% |

*2nd run prompt tok* far below *prompt tok* means the prompt cache works.

## Stage 5a: speed vs. filled context (llama-bench, q8_0 KV, split +3)

| context depth (tokens) | tg tok/s | vs empty | pp tok/s |
|---|---|---|---|
| 0 | 61.6 | 100% | 4343 |
| 16384 | 62.4 | 101% | 4189 |
| 65536 | 58.2 | 94% | 3824 |
| 126976 | 59.0 | 96% | 3432 |

## Stage 5b: context size (real server, tightest split that survived load)

| ctx | KV | --fit CPU layers | n-cpu-moe used | tg prose | tg code | pp long |
|---|---|---|---|---|---|---|
| 65536 | f16 | 27.0 | 26 | 70.7 | 78.3 | 2996 |
| 65536 | q8_0 | 25.0 | 25 | 77.2 | 90.6 | 3054 |
| 131072 | f16 | 30.0 | 30 | 64.0 | 73.4 | 2763 |
| 131072 | q8_0 | 27.0 | 27 | 70.9 | 82.9 | 2926 |
| 262144 | f16 | 37.0 | 37 | 56.8 | 65.2 | 2417 |
| 262144 | q8_0 | 31.0 | 33 | 61.9 | 68.9 | 2585 |

*tg* here is at a short context; combine with stage 5a for long conversations.

## Decisions and suggested profile lines

```bash
# stage 5: largest context >= 131072 within 0.10 of the best speed: ctx=131072 kv=q8_0 n-cpu-moe=27 (76.87 tok/s)

# --- suggested lines for profiles/qwen4.conf ---
UBATCH=2048
BATCH=4096
THREADS=16
# N_CPU_MOE: stage 3 not run
MTP=1
# context (stage 5): use these instead of the N_CPU_MOE above for the long-context setup
CTX=131072
KV_TYPE=q8_0
N_CPU_MOE=28   # tightest surviving split 27 + 1 layer(s) VRAM margin
```
