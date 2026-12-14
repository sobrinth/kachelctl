# Autotune report: qwen4 (2026-12-14T22:59:18+01:00)

## Context

| key | value |
|---|---|
| profile | qwen4 |
| date | 2026-12-14T22:59:18+01:00 |
| model | /home/dsb/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf |
| llama | version: 1.1.1-dev (build 13314, commit 1c67757a4) |
| driver | 620.85.02 |
| vram_free | 14222 MiB |
| power_limit | 300.00 W |
| governor | powersave |
| epp | balance_performance |
| x3d_mode | frequency |
| kernel | 7.3.8-1-cachyos |
| reps | 3 |

## Stage 1: GPU/CPU split × prompt batch (llama-bench, depth 0)

| n-cpu-moe | ubatch | tg tok/s | pp tok/s |
|---|---|---|---|
| 22 | 512 | 71.1 | 2374 |
| 24 | 512 | 69.3 | 2322 |
| 24 | 2048 | 69.2 | 4540 |
| 28 | 512 | 61.1 | 2158 |
| 28 | 2048 | 60.8 | 4313 |
| 28 | 4096 | 61.7 | 5156 |
| 32 | 512 | 54.2 | 1976 |
| 32 | 2048 | 54.4 | 4064 |
| 32 | 4096 | 54.4 | 4901 |
| 36 | 512 | 49.0 | 1810 |
| 36 | 2048 | 50.6 | 3824 |
| 36 | 4096 | 48.9 | 4720 |
| 20 | 512 | doesn't fit |  |
| 20 | 2048 | doesn't fit |  |
| 22 | 2048 | doesn't fit |  |
| 24 | 4096 | doesn't fit |  |
| 26 | 4096 | doesn't fit |  |

## Stage 2a: threads / CPU pinning

| variant | tg tok/s | pp tok/s |
|---|---|---|
| threads-16 | 65.4 | 4442 |
| threads-16-strict | 66.5 | 4444 |
| threads-8-otherccd | 67.1 | 4410 |
| threads-8-vcache | 64.3 | 4239 |

## Stage 2b: memory modes

| variant | tg tok/s | pp tok/s |
|---|---|---|
| mem-base | 64.6 | 4416 |
| mem-lazy-off | 64.7 | 4526 |
| mem-load-mmap | 65.6 | 2623 |

## What `--fit` chooses (llama-fit-params)

```
0.02.174.428 I llama_fit_params: printing fitted CLI arguments to stdout...
-c 65536 -ngl 42 -ot "blk\.13\.ffn_down.*=CPU,blk\.14\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.15\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.16\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.17\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.18\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.19\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.20\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.21\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.22\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.23\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.24\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.25\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.26\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.27\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.28\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.29\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.30\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.31\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.32\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.33\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.34\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.35\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.36\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.37\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.38\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.39\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.40\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"
```

## Stage 3: real server (context allocated, speed prompt)

| variant | tg prose tok/s | tg code tok/s | pp tok/s (long) | prompt tok | 2nd run prompt tok | MTP accept |
|---|---|---|---|---|---|---|
| fit | 59.6 ± 0.2 | 59.6 ± 0.1 | 3168 | 4131 | 4 | - |
| pinned-n24 | 63.7 ± 0.1 | 64.2 ± 0.0 | 3274 | 4131 | 4 | - |
| mtp | failed to start |  |  |  |  |

*2nd run prompt tok* far below *prompt tok* means the prompt cache works.

## Decisions and suggested profile lines

```bash
# stage 1: best split n-cpu-moe=24, ubatch=2048 (llama-bench at empty context)
# stage 2a: best threads variant: threads-16-strict
# stage 2b: best memory mode: mem-lazy-off
# stage 2: control re-run of mem-lazy-off: 65.55 vs 64.74 tok/s (drift 1.3%)
# stage 3: pinned n-cpu-moe=24 (63.97 tok/s) beats --fit (59.58 tok/s) by >5%
# stage 3: MTP failed to start (see server-mtp.log)

# --- suggested lines for profiles/qwen4.conf ---
UBATCH=2048
BATCH=4096
THREADS=16
EXTRA_ARGS=(-C 0xffff --cpu-strict 1)
LAZY_MODE=off
N_CPU_MOE=24
MTP=0
```
