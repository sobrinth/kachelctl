#!/usr/bin/env bash
# Clone/update and build llama.cpp with CUDA for the RTX 5070 Ti (Blackwell, sm_120).
#
#   scripts/build-llama.sh            # latest master
#   scripts/build-llama.sh b12345     # a release tag / commit / branch
#   scripts/build-llama.sh pr/33626   # an open pull request (for brand-new model support)
#
# Extra cmake flags: CMAKE_EXTRA="-DGGML_CUDA_FA_ALL_QUANTS=ON" scripts/build-llama.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"

REF="${1:-}"

# --- CUDA toolkit ----------------------------------------------------------
# Arch's cuda package puts nvcc in /opt/cuda/bin and sets NVCC_CCBIN (a gcc version nvcc accepts).
_user_ccbin="${NVCC_CCBIN:-}"
# cuda.sh uses append_path, which only exists in login shells (/etc/profile)
type append_path >/dev/null 2>&1 || append_path() { case ":$PATH:" in *":$1:"*) ;; *) PATH="${PATH:+$PATH:}$1" ;; esac; }
[ -f /etc/profile.d/cuda.sh ] && source /etc/profile.d/cuda.sh
# your own choice wins, e.g. if nvcc rejects the system gcc:  NVCC_CCBIN=/usr/bin/g++-14 scripts/build-llama.sh
[ -n "$_user_ccbin" ] && NVCC_CCBIN="$_user_ccbin"
export PATH="/opt/cuda/bin:$PATH"
if ! command -v nvcc >/dev/null; then
  echo "nvcc not found. Install the CUDA toolkit first:  sudo pacman -S cuda" >&2
  exit 1
fi
echo "nvcc: $(nvcc --version | tail -1)"

# --- source ------------------------------------------------------------------
if [ ! -d "$LLAMA_SRC/.git" ]; then
  mkdir -p "$(dirname "$LLAMA_SRC")"
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$LLAMA_SRC"
fi
cd "$LLAMA_SRC"
git fetch --tags origin
if [ -z "$REF" ]; then
  git checkout -q master && git merge -q --ff-only origin/master
elif [[ "$REF" == pr/* ]]; then
  n="${REF#pr/}"
  git fetch origin "pull/$n/head:pr-$n" --force
  git checkout -q "pr-$n"
else
  git checkout -q "$REF"
fi
echo "llama.cpp at: $(git log -1 --format='%h %cd %s' --date=short)"

# --- build -------------------------------------------------------------------
cmake_args=(
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=120   # RTX 50xx; "native" also works but needs the GPU visible at build time
  -DGGML_NATIVE=ON                 # optimise CPU code for this Zen 4 (AVX-512) - matters for CPU-side experts
  -DBUILD_SHARED_LIBS=OFF
)
[ -n "${NVCC_CCBIN:-}" ] && cmake_args+=(-DCMAKE_CUDA_HOST_COMPILER="$NVCC_CCBIN")
# shellcheck disable=SC2206
[ -n "${CMAKE_EXTRA:-}" ] && cmake_args+=($CMAKE_EXTRA)

# --fresh: re-run configure from scratch so options removed from CMAKE_EXTRA don't linger in the cache
cmake --fresh -S . -B build "${cmake_args[@]}"
cmake --build build -j"$(nproc)" --target llama-server llama-cli llama-bench \
  llama-fit-params llama-perplexity llama-batched-bench

echo
echo "Built: $LLAMA_BIN/llama-server"
"$LLAMA_BIN/llama-server" --version 2>&1 | tail -2
