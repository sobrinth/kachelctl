# Autotune report: qwen4 (2026-12-14T22:43:29+01:00)

## Context

| key | value |
|---|---|
| profile | qwen4 |
| date | 2026-12-14T22:43:29+01:00 |
| model | /home/dsb/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf |
| llama | version: 1.1.1-dev (build 13314, commit 1c67757a4) |
| driver | 620.85.02 |
| vram_free | 14102 MiB |
| power_limit | 300.00 W |
| governor | powersave |
| epp | balance_performance |
| x3d_mode | frequency |
| kernel | 7.3.8-1-cachyos |
| reps | 3 |

## Stage 1: GPU/CPU split × prompt batch (llama-bench, depth 0)

| n-cpu-moe | ubatch | tg tok/s | pp tok/s |
|---|---|---|---|
| 22 | 512 | 69.5 | 1100 |
| 24 | 512 | 65.8 | 1079 |
| 24 | 2048 | 65.5 | 2652 |
| 28 | 512 | 59.7 | 995 |
| 28 | 2048 | 59.2 | 2448 |
| 28 | 4096 | 59.6 | 3436 |
| 32 | 512 | 52.8 | 887 |
| 32 | 2048 | 53.6 | 2220 |
| 32 | 4096 | 52.6 | 3152 |
| 36 | 512 | 48.1 | 794 |
| 36 | 2048 | 46.3 | 1984 |
| 36 | 4096 | 48.0 | 2942 |
| 20 | 512 | doesn't fit |  |
| 20 | 2048 | doesn't fit |  |
| 22 | 2048 | doesn't fit |  |
| 24 | 4096 | doesn't fit |  |
| 26 | 4096 | doesn't fit |  |

## Stage 2a: threads / CPU pinning

| variant | tg tok/s | pp tok/s |
|---|---|---|
| threads-16 | 69.4 | 1114 |
| threads-16-strict | 71.2 | 1101 |
| threads-8-otherccd | 68.6 | 1106 |
| threads-8-vcache | 75.1 | 1106 |

## Stage 2b: memory modes

| variant | tg tok/s | pp tok/s |
|---|---|---|
| mem-base | 66.1 | 1082 |
| mem-lazy-off | 72.6 | 1100 |
| mem-load-none | 75.1 | 2355 |

## What `--fit` chooses (llama-fit-params)

```
0.01.992.767 I llama_fit_params: printing fitted CLI arguments to stdout...
-c 65536 -ngl 42 -ot "blk\.17\.ffn_(gate|gate_up|down).*=CPU,blk\.18\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.19\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.20\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.21\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.22\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.23\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.24\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.25\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.26\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.27\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.28\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.29\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.30\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.31\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.32\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.33\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.34\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.35\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.36\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.37\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.38\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.39\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.40\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"
```

## Stage 3: real server (context allocated, speed prompt)

| variant | tg tok/s | pp tok/s (long) | prompt tok | 2nd run prompt tok | MTP accept |
|---|---|---|---|---|---|
| fit | 66.2 ± 0.4 | 1521 | 4131 | 4 | - |
| pinned-n22 | failed to start |  |  |  |  |
| pinned-n24 | 60.2 ± 0.8 | 1560 | 4131 | 4 | - |
| mtp | 68.3 ± 1.3 | 1329 | 4131 | 4 | 61% |

*2nd run prompt tok* far below *prompt tok* means the prompt cache works.

## Stage 4: quality (answers in `quality/`)

| prompt | verdict | note | output tokens |
|---|---|---|---|
| reasoning | pass |  | 606 |
| reasoning-nothink | pass |  | 254 |
| facts-cantons | pass |  | 1694 |
| format-json | pass | wrapped in code fence | 64 |
| code-rust | manual |  | 6908 |
| german | manual |  | 176 |

## Decisions and suggested profile lines

```bash
# stage 1: best split n-cpu-moe=22, ubatch=512 (llama-bench at empty context)
# stage 2a: best threads variant: threads-8-vcache
# stage 2b: best memory mode: mem-load-none
# stage 3: keep --fit (66.18 tok/s); pinned n-cpu-moe=24 gave 60.20 tok/s
# stage 3: MTP on: 68.29 vs 66.18 tok/s

# --- suggested lines for profiles/qwen4.conf ---
UBATCH=512
BATCH=4096
THREADS=8
EXTRA_ARGS=(-C 0xff --cpu-strict 1)
LOAD_MODE=none
# N_CPU_MOE stays empty (--fit)
MTP=1
```
