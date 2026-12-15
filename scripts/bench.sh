#!/usr/bin/env bash
# Quick manual llama-bench sweep over --n-cpu-moe for a profile's model (for the full automated
# tuning use scripts/autotune.sh). One llama-bench call per value, because llama-bench aborts the
# whole sweep at the first configuration that does not fit into VRAM.
#
#   scripts/bench.sh                          # profile qwen4, n-cpu-moe 28,24,20,16,12,8
#   scripts/bench.sh qwen4 "22,20,18"         # custom values (tried from high to low)
#   UBATCH_SWEEP="512,2048" scripts/bench.sh  # also compare prompt batch sizes
#   THREADS_SWEEP="8,16" scripts/bench.sh     # also compare thread counts
#   DEPTH=32768 scripts/bench.sh              # measure with a filled context (closer to real chats)
#
# pp = prompt processing tok/s (reading input), tg = generation tok/s (writing).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"
require_llama_bin

PROFILE="${1:-qwen4}"
SWEEP="${2:-28,24,20,16,12,8}"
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
  -m "$MODEL" -ngl 999
  -t "${THREADS_SWEEP:-16}"
  -ub "${UBATCH_SWEEP:-512}" -b 4096
  -fa 1 -p 4096 -n 128 -r 3
  -o md
)
[ -n "$LAZY_MODE" ] && args+=(--lazy-mode "$LAZY_MODE")
[ -n "${DEPTH:-}" ] && args+=(-d "$DEPTH")

for n in $(tr ',' '\n' <<<"$SWEEP" | sort -rn); do
  echo; echo "### n-cpu-moe = $n"
  "$LLAMA_BIN/llama-bench" "${args[@]}" -ncmoe "$n" || { echo "n-cpu-moe=$n: does not fit (stopping)"; break; }
done
