#!/usr/bin/env bash
# Download GGUFs from Hugging Face into ~/models/<org>/<repo>/ (resumable; re-run to continue).
#
#   scripts/download.sh qwen4               # preset (see list below)
#   scripts/download.sh <org/repo> <glob>   # anything else, e.g.
#   scripts/download.sh unsloth/Qwen4-35B-A3B-GGUF 'UD-Q3_K_XL/*'
#
# Uses the official `hf` CLI via uvx (nothing installed globally).
# Gated/private repos: run `uvx --from huggingface_hub hf auth login` once.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"

case "${1:-}" in
  qwen4|qwen4-q4)      REPO=unsloth/Qwen4-35B-A3B-GGUF; GLOB='UD-Q4_K_XL/*' ;;   # 36.2 GB - recommended
  qwen4-q6)            REPO=unsloth/Qwen4-35B-A3B-GGUF; GLOB='UD-Q6_K_XL/*' ;;   # 52.2 GB - higher quality, slower
  qwen4-q3)            REPO=unsloth/Qwen4-35B-A3B-GGUF; GLOB='UD-Q3_K_XL/*' ;;   # 30.9 GB - faster, a bit dumber
  qwen4-vision)        REPO=unsloth/Qwen4-35B-A3B-GGUF; GLOB='mmproj-BF16.gguf' ;; # 0.9 GB image input
  # ---- uncensored (abliterated) community builds, see CHECKLIST.md section 6 ----
  qwen4-abliterated)   REPO=prithivMLmods/Huihui-Qwen4-35B-A3B-abliterated-GGUF
                       GLOB='Huihui-Qwen4-35B-A3B-abliterated.Q4_K_M.gguf' ;;     # 36.1 GB (huihui-ai)
  qwen4-abliterated-ud) REPO=Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF
                       GLOB='Qwen4-35B-A3B-UD-Q4_K_M-abliterated-*' ;;            # 35.2 GB (Unsloth layout)
  ""|-h|--help)
    sed -n '2,9p' "$0"; echo; grep -E '^\s+[a-z0-9|-]+\)' "$0" | sed 's/).*REPO=/  ->  /; s/;.*GLOB=/  /; s/ ;;.*//'
    exit 0 ;;
  */*)                 REPO="$1"; GLOB="${2:?give a filename glob, e.g. '*Q4_K_M*'}" ;;
  *) echo "unknown preset: $1 (try --help)" >&2; exit 1 ;;
esac

DEST="$MODELS_DIR/$REPO"
mkdir -p "$DEST"
echo "Downloading $REPO  [$GLOB]  ->  $DEST"
uvx --from huggingface_hub hf download "$REPO" --include "$GLOB" --local-dir "$DEST"
echo
du -sh "$DEST"
