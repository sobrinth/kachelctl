#!/usr/bin/env bash
# Find the best GPU/CPU split for a profile's model with llama-bench.
# Sweeps --n-cpu-moe (how many layers keep their experts in RAM): lower = more on GPU = faster,
# until VRAM runs out (those runs fail with an out-of-memory error, which is expected).
#
#   scripts/bench.sh                          # profile qwen4, default sweep
#   scripts/bench.sh qwen4 "10,14,18,22"      # custom n-cpu-moe sweep
#   UBATCH_SWEEP="512,2048" scripts/bench.sh  # also compare prompt batch sizes
#   THREADS_SWEEP="8,16" scripts/bench.sh     # also compare thread counts
#   DEPTH=32768 scripts/bench.sh              # measure with a filled context (closer to real chats)
#
# Read the table: pp = prompt processing tok/s (reading input), tg = generation tok/s (writing).
# llama-bench allocates no real context, so leave headroom: rather than guessing "+1", prefer the
# automatic split (--fit, the default in serve.sh) unless a fixed N_CPU_MOE is measurably faster.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"

PROFILE="${1:-qwen4}"
SWEEP="${2:-8,12,16,20,24,28}"
_lazy_env="${LAZY_MODE:-}"
MODEL=""; LAZY_MODE=""
source "$HERE/profiles/$PROFILE.conf"
[ -n "$_lazy_env" ] && LAZY_MODE="$_lazy_env"
[[ "$MODEL" == /* ]] || MODEL="$MODELS_DIR/$MODEL"
# shellcheck disable=SC2086
for f in $MODEL; do [ -f "$f" ] && { MODEL="$f"; break; }; done
[ -f "$MODEL" ] || { echo "model missing: $MODEL"; exit 1; }

nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/VRAM in use before start: /'

args=(
  -m "$MODEL"
  -ngl 999 -ncmoe "$SWEEP"
  -t "${THREADS_SWEEP:-16}"
  -ub "${UBATCH_SWEEP:-512}" -b 4096
  -fa 1
  -p 4096 -n 128 -r 3
  -o md
)
[ -n "$LAZY_MODE" ] && args+=(--lazy-mode "$LAZY_MODE")
[ -n "${DEPTH:-}" ] && args+=(-d "$DEPTH")
"$LLAMA_BIN/llama-bench" "${args[@]}"
