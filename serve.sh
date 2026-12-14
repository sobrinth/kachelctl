#!/usr/bin/env bash
# Start llama-server with a profile from ./profiles (default: qwen4).
#
#   ./serve.sh                    # profiles/qwen4.conf
#   ./serve.sh qwen4-fast         # profiles/qwen4-fast.conf
#   ./serve.sh qwen4 -c 131072    # anything after the profile is passed straight to llama-server
#   CTX=32768 N_CPU_MOE=14 ./serve.sh   # profile variables can also be overridden via env
#   DRY_RUN=1 ./serve.sh          # only print the command
#
# Then open http://127.0.0.1:8642 (built-in chat UI) or use the OpenAI-compatible API at /v1.
# Stop with Ctrl+C.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/config.sh"

PROFILE="${1:-qwen4}"; [ $# -gt 0 ] && shift
PROFILE_FILE="$HERE/profiles/$PROFILE.conf"
[ -f "$PROFILE_FILE" ] || { echo "no such profile: $PROFILE_FILE"; ls "$HERE/profiles"; exit 1; }

# ---- defaults (a profile overrides these; env overrides the profile) ---------
_env_snapshot="$(declare -p $(compgen -v) 2>/dev/null | grep -E '^declare -[-x]+ (CTX|N_CPU_MOE|THREADS|KV_TYPE|FLASH_ATTN|MTP|MTP_DRAFT|TEMP|TOP_P|TOP_K|MIN_P|PRESENCE_PENALTY|REPEAT_PENALTY|REASONING|REASONING_EFFORT|REASONING_BUDGET|LAZY_MODE|PLE_CPU|MODEL|MMPROJ)=' || true)"
MODEL=""                # path or glob below $MODELS_DIR; for split models point at the -00001-of- file
MMPROJ=""               # optional vision projector (image input)
ALIAS="local"           # model name shown to API clients
CTX=65536               # context window in tokens (model supports up to 1M; costs VRAM)
N_CPU_MOE=""            # MoE layers whose experts stay in RAM. empty = let --fit decide automatically
THREADS=16              # CPU threads for the experts in RAM (16 = physical cores of the 7950X3D)
KV_TYPE="f16"           # KV cache precision: f16 | q8_0 (half the VRAM, tiny quality loss)
FLASH_ATTN="auto"       # on | off | auto
PLE_CPU=1               # Qwen4 n-gram table (per_layer_token_embd) pinned to CPU + mmap; 0 for other models
LAZY_MODE="on"          # n-gram table: on = read from disk on demand, off = keep resident in RAM
MTP=0                   # 1 = multi-token-prediction speculative decoding (faster generation, test it)
MTP_DRAFT=2             # tokens drafted per step when MTP=1
REASONING="on"          # thinking: on | off | auto
REASONING_EFFORT="default"   # default | low | high | xhigh  (template-dependent)
REASONING_BUDGET=-1     # max thinking tokens, -1 = unlimited
TEMP=1.0; TOP_P=0.95; TOP_K=20; MIN_P=0.0; PRESENCE_PENALTY=0.0; REPEAT_PENALTY=1.0
EXTRA_ARGS=()

# shellcheck source=/dev/null
source "$PROFILE_FILE"
eval "$_env_snapshot"   # env vars win over the profile

# ---- resolve model file ----------------------------------------------------
resolve() {
  local pat="$1" f
  [[ "$pat" == /* ]] || pat="$MODELS_DIR/$pat"
  # shellcheck disable=SC2086
  for f in $pat; do [ -f "$f" ] && { echo "$f"; return; }; done
  return 1
}
MODEL_PATH="$(resolve "$MODEL")" || {
  echo "Model not found: $MODEL (under $MODELS_DIR)"
  echo "Download it first, e.g.:  scripts/download.sh ${DOWNLOAD_PRESET:-qwen4}"
  exit 1
}
[ -x "$LLAMA_BIN/llama-server" ] || { echo "llama-server missing - run scripts/build-llama.sh"; exit 1; }

# ---- build command line ---------------------------------------------------
args=(
  -m "$MODEL_PATH"
  --alias "$ALIAS"
  --host "$HOST" --port "$PORT"
  -c "$CTX" -np 1
  -t "$THREADS"
  -fa "$FLASH_ATTN"
  -ctk "$KV_TYPE" -ctv "$KV_TYPE"
  --jinja
  # default sampling (clients may override per request)
  --temp "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --min-p "$MIN_P"
  --presence-penalty "$PRESENCE_PENALTY" --repeat-penalty "$REPEAT_PENALTY"
  --reasoning "$REASONING" --reasoning-effort "$REASONING_EFFORT" --reasoning-budget "$REASONING_BUDGET"
  --metrics
)
# Qwen4's 20B n-gram embedding table: keep it on the CPU side, memory-mapped
[ "$PLE_CPU" = 1 ] && args+=(-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode "$LAZY_MODE")
if [ -n "$N_CPU_MOE" ]; then
  # manual GPU/CPU split: everything on GPU except the experts of the first N layers
  args+=(--fit off -ngl 999 --n-cpu-moe "$N_CPU_MOE")
else
  args+=(--fit on)   # auto: llama.cpp computes the split from free VRAM
fi
[ "$MTP" = 1 ] && args+=(--spec-type draft-mtp --spec-draft-n-max "$MTP_DRAFT")
if [ -n "$MMPROJ" ]; then MMPROJ_PATH="$(resolve "$MMPROJ")" && args+=(--mmproj "$MMPROJ_PATH"); fi
[ -n "$API_KEY" ] && args+=(--api-key "$API_KEY")
args+=("${EXTRA_ARGS[@]}" "$@")

echo "Profile: $PROFILE   Model: $MODEL_PATH"
echo "UI/API:  http://$HOST:$PORT   (model name: $ALIAS)"
echo "+ llama-server ${args[*]}"
[ -n "${DRY_RUN:-}" ] && exit 0
exec "$LLAMA_BIN/llama-server" "${args[@]}"
