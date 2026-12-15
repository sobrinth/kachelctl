#!/usr/bin/env bash
# kv-compare.sh [profile] -- does a quantized KV cache change the model's predictions?
#
# Runs llama-perplexity twice over the same local text: once with an f16 KV cache (saving its logits as the
# reference), once with each KV type in KV_TYPES, reporting KL divergence against f16 and how often the top
# token stays the same. KLD is the standard measure for quantization damage: it sees every token's
# distribution, so one run says more than many sampled answers.
#
# Env: KV_TYPES (default "f16 q8_0"; f16 vs its own reference = noise floor; "f16/q8_0" = K f16, V q8_0), CTX_CHUNK (chunk size, default 8192: KV errors grow with depth),
#      CHUNKS (default 4), CORPUS (text file; default: built from local docs + source code),
#      N_CPU_MOE (default: profile value), KLD_DIR (reference logits, ~0.5 MB per scored token;
#      default $MODELS_DIR/.cache/kld, kept outside the repo and the backups)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"
require_llama_bin
PROFILE="${1:-qwen4}"
# shellcheck source=/dev/null
source "$HERE/profiles/$PROFILE.conf"
MODEL_PATH="$MODELS_DIR/$MODEL"

KV_TYPES="${KV_TYPES:-f16 q8_0}"   # f16 first = control: run-to-run noise floor (threads, CUDA reductions)
CHUNK="${CTX_CHUNK:-8192}"
CHUNKS="${CHUNKS:-4}"
KLD_DIR="${KLD_DIR:-$MODELS_DIR/.cache/kld}"
OUT="$HERE/docs/tuning/$PROFILE/kv-compare_$(date +%Y-%m-%d_%H%M)"
mkdir -p "$KLD_DIR" "$OUT"

if nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -q llama-; then
  echo "!! a llama process is using the GPU; stop it first" >&2; exit 1
fi

# corpus: mixed prose (English docs) and code, the two things this model is used for
CORPUS="${CORPUS:-$KLD_DIR/corpus.txt}"
if [ ! -s "$CORPUS" ]; then
  {
    cat "$HERE"/docs/arc42/*.md "$HERE"/CHECKLIST.md
    cat "$LLAMA_SRC"/docs/build.md "$LLAMA_SRC"/tools/server/README.md
    cat "$LLAMA_SRC"/src/llama-context.cpp "$LLAMA_SRC"/common/fit.cpp
  } > "$CORPUS"
fi
echo "corpus: $CORPUS ($(wc -c < "$CORPUS") bytes), $CHUNKS chunks x $CHUNK tokens"

common=(-m "$MODEL_PATH" -f "$CORPUS" -c "$CHUNK" -b "$CHUNK" -ub "${UBATCH:-2048}" --chunks "$CHUNKS"
        -fa on -ngl 999 --n-cpu-moe "${N_CPU_MOE:-28}" -t "${THREADS:-16}")
[ -n "${LAZY_MODE:-}" ] && common+=(-lzm "$LAZY_MODE")
[ -n "${LOAD_MODE:-}" ] && common+=(-lm "$LOAD_MODE")

# one reference per llama.cpp build: a reference from another build would count build changes as KV damage
BUILD_ID="$(basename "$(dirname "$LLAMA_BIN")")"   # e.g. stable-fdbe493884ea
BASE="$KLD_DIR/$(basename "$MODEL_PATH" .gguf)-c$CHUNK-n$CHUNKS.$BUILD_ID.f16.logits"
echo "llama.cpp build: $BUILD_ID" | tee "$OUT/build.txt"
if [ ! -s "$BASE" ]; then
  echo "== reference run (f16 KV) -> $BASE"
  "$LLAMA_BIN/llama-perplexity" "${common[@]}" -ctk f16 -ctv f16 --kl-divergence-base "$BASE" \
    > "$OUT/reference.log" 2>&1 || { tail -5 "$OUT/reference.log"; exit 1; }
  grep -E 'Final estimate' "$OUT/reference.log" || true
fi

for kv in $KV_TYPES; do   # "q8_0" = K and V; "f16/q8_0" = K f16, V q8_0
  ctk="${kv%/*}"; ctv="${kv#*/}"; name="${kv//\//-}"
  echo "== K $ctk, V $ctv vs f16"
  "$LLAMA_BIN/llama-perplexity" "${common[@]}" -ctk "$ctk" -ctv "$ctv" --kl-divergence-base "$BASE" --kl-divergence \
    > "$OUT/$name.log" 2>&1 || { tail -5 "$OUT/$name.log"; exit 1; }
  # the KLD summary block at the end of the log
  sed -n '/====== Perplexity statistics/,$p' "$OUT/$name.log" | grep -vE '^\s*$' | tee "$OUT/$name.summary.txt"
done
echo "== logs in $OUT"
cat <<'EOF'
How to read it (rules of thumb from llama.cpp's quantization work):
  First subtract the f16-vs-f16 noise floor. Then: mean KLD < 0.005 and "Same top p" > 98%: no practical difference.
  Mean KLD 0.01-0.05: noticeable in long generations (code, other languages first).
  For scale: the 4-bit weight quantization itself is usually a few hundredths of KLD vs BF16.
EOF
