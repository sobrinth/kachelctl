# Autotune report: qwen4 (2026-12-14T23:49:21+01:00)

## Context

| key | value |
|---|---|
| profile | qwen4 |
| date | 2026-12-14T23:49:21+01:00 |
| model | /home/dsb/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf |
| llama | version: 1.1.1-dev (build 13314, commit 1c67757a4) |
| driver | 620.85.02 |
| vram_free | 14543 MiB |
| power_limit | 300.00 W |
| governor | powersave |
| epp | balance_performance |
| x3d_mode | frequency |
| kernel | 7.3.8-1-cachyos |
| reps | 3 |

## Stage 1: GPU/CPU split × prompt batch (llama-bench, depth 0)

| n-cpu-moe | ubatch | tg tok/s | pp tok/s |
|---|---|---|---|

## Stage 4: quality (answers in `quality/`)

| prompt | verdict | note | output tokens |
|---|---|---|---|
| reasoning | pass |  | 568 |
| reasoning-nothink | pass |  | 413 |
| facts-cantons | pass |  | 689 |
| format-json | pass | wrapped in code fence | 56 |
| code-rust | manual |  | 7536 |
| german | manual |  | 133 |

## Decisions and suggested profile lines

```bash
# --- suggested lines for profiles/qwen4.conf ---
UBATCH=2048
BATCH=4096
THREADS=16
# N_CPU_MOE: stage 3 not run
MTP=1
```
