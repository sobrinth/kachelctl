# Tuning log: qwen4 (Qwen4-35B-A3B, Unsloth UD-Q4_K_XL)

Newest first. Automated runs live in `qwen4/<date>/summary.md`; this file holds the conclusions.

## 2026-12-14: autotune run 1 ([report](qwen4/2026-12-14_2243/summary.md))

**Measurement noise:** the identical config (8 threads on the V-cache CCD, mmap) gave 75.1 and 66.1 tok/s one minute
apart; within-run stddev was only ±0.3–0.9. Across separate mmap'd llama-bench runs tg scatters 66–75 tok/s, so
differences below ~13% between mmap runs are not evidence. Likely cause (unverified): page mapping differs per mmap load.

| Finding | Decision |
|---|---|
| `--load-mode none`: pp 2355 vs ~1100 tok/s (×2.2), tg at the top of the range | **adopted** (`LOAD_MODE=none` in the profile) |
| `--fit` 66.2 tok/s vs pinned `n-cpu-moe` 24: 60.2 (22 OOMs once the 64k KV cache is allocated) | **keep `--fit`**; it places ~22.5 layers on the CPU (part of layer 17 plus 18–40) |
| Prompt cache: 2nd identical long prompt processed 4 of 4131 tokens | works as is |
| 8 threads pinned to V-cache CCD (75.1) vs 16 threads (69.4) | open: within mmap noise, re-measure with `load-none` |
| ubatch 512 vs 2048 | open: measured without `load-none` |
| MTP: +3% prose tg (68.3 vs 66.2), −13% pp, 61% accepted; in the quality run with MTP on: code 75, JSON 95, German 56 tok/s | open: re-measure with the new code speed prompt |
| Quality: reasoning (300), cantons, JSON all pass; JSON wrapped in a code fence | fine |
| Thinking is long: 1694 tokens for the canton question, 6908 for the Rust function | consider `REASONING_EFFORT=low` / `qwen4-fast` for everyday use |

Script fixes after this run: memory mode applied in every stage (stage 1 ran without it), control re-run with drift
warning, code speed prompt for MTP.

## 2026-12-14: baseline (first start, untuned)

- llama.cpp build 13314 (`1c67757a4`), CUDA 13.5, gcc 16.2.1, driver 620.85.02
- `./serve.sh` defaults: `--fit on --fit-target 1536`, ctx 65536, f16 KV, ubatch 512, 16 threads, lazy-mode on, MTP off
- Load: 3.8 s (file in page cache right after download)
- `--fit` placed some expert layers on the CPU by itself (log: "tensor overrides to CPU are used with mmap"); exact split not logged
- The MTP head (`blk.40.nextn.*`) is part of the GGUF; unused while MTP is off
- **Generation: 61.1 tok/s** average over 2572 tokens (64 → 59 tok/s as the context filled to 2.6k); browser chat, thinking on
- Prompt speed not measured yet (31-token prompt only)

Next: `scripts/autotune.sh` (split × ubatch, threads/pinning, memory modes, MTP, quality).
