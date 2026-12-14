# Shared settings, sourced by every script. Override any of these via environment variables.
LLAMA_SRC="${LLAMA_SRC:-$HOME/.local/src/llama.cpp}"   # llama.cpp git checkout
LLAMA_BIN="${LLAMA_BIN:-$LLAMA_SRC/build/bin}"          # where llama-server / llama-bench end up
MODELS_DIR="${MODELS_DIR:-$HOME/models}"               # all GGUFs live here, as <org>/<repo>/...
HOST="${HOST:-127.0.0.1}"                               # 0.0.0.0 to reach it from the LAN (then set API_KEY!)
PORT="${PORT:-8642}"
API_KEY="${API_KEY:-}"                                  # optional bearer token for the server
FIT_TARGET_DEFAULT="${FIT_TARGET_DEFAULT:-1536}"         # MiB VRAM --fit keeps free (desktop/browser grow)
