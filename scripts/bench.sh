#!/usr/bin/env bash
# Find the best GPU/CPU split for a profile's model with llama-bench.
# Sweeps --n-cpu-moe (how many layers keep their experts in RAM): lower = more on GPU = faster,
# until VRAM runs out (those runs fail with an out-of-memory error, which is expected).
#
#   scripts/bench.sh                     # profile qwen4, default sweep
#   scripts/bench.sh qwen4 "10,14,18,22"  # custom sweep
#   THREADS_SWEEP="8,16" scripts/bench.sh # also compare thread counts
#
# Read the table: pp = prompt processing tok/s (reading input), tg = generation tok/s (writing).
# Pick the smallest n_cpu_moe that ran, then put N_CPU_MOE=<that+1 or +2> in the profile
# (headroom for the KV cache of your context size, which llama-bench does not allocate).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"

PROFILE="${1:-qwen4}"
SWEEP="${2:-8,12,16,20,24,28}"
MODEL=""; LAZY_MODE=on
source "$HERE/profiles/$PROFILE.conf"
[[ "$MODEL" == /* ]] || MODEL="$MODELS_DIR/$MODEL"
[ -f "$MODEL" ] || { echo "model missing: $MODEL"; exit 1; }

nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/VRAM in use before start: /'

"$LLAMA_BIN/llama-bench" \
  -m "$MODEL" \
  -ngl 999 -ncmoe "$SWEEP" \
  -t "${THREADS_SWEEP:-16}" \
  -fa 1 \
  -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode "$LAZY_MODE" \
  -p 2048 -n 128 -r 2 \
  -o md
