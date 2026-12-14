# Tuning log: qwen4 (Qwen4-35B-A3B, Unsloth UD-Q4_K_XL)

Newest first. Automated runs live in `qwen4/<date>/summary.md`; this file holds the conclusions.

## 2026-12-14: baseline (first start, untuned)

- llama.cpp build 13314 (`1c67757a4`), CUDA 13.5, gcc 16.2.1, driver 620.85.02
- `./serve.sh` defaults: `--fit on --fit-target 1536`, ctx 65536, f16 KV, ubatch 512, 16 threads, lazy-mode on, MTP off
- Load: 3.8 s (file in page cache right after download)
- `--fit` placed some expert layers on the CPU by itself (log: "tensor overrides to CPU are used with mmap"); exact split not logged
- The MTP head (`blk.40.nextn.*`) is part of the GGUF; unused while MTP is off
- **Generation: 61.1 tok/s** average over 2572 tokens (64 → 59 tok/s as the context filled to 2.6k); browser chat, thinking on
- Prompt speed not measured yet (31-token prompt only)

Next: `scripts/autotune.sh` (split × ubatch, threads/pinning, memory modes, MTP, quality).
