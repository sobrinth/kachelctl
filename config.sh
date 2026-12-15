# Shared settings, sourced by every script. Override any of these via environment variables.
LLAMA_SRC="${LLAMA_SRC:-$HOME/.local/src/llama.cpp}"   # llama.cpp git checkout (docs, helper scripts)
# llama.cpp binaries: the build pinned in kachel.lock (`kachelctl build`), unless LLAMA_BIN is set.
# Empty if there is none yet (download.sh and ask.sh don't need it); require_llama_bin stops other scripts.
if [ -z "${LLAMA_BIN:-}" ]; then
  _here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  _kachelctl="$(command -v kachelctl || echo "$_here/target/release/kachelctl")"
  LLAMA_BIN="$("$_kachelctl" --config-dir "$_here" bin 2>/dev/null || true)"
  unset _here _kachelctl
fi
require_llama_bin() {
  [ -x "${LLAMA_BIN:-}/llama-server" ] && return
  echo "no llama.cpp build: install kachelctl (cargo install --path crates/kachelctl), then run: kachelctl build" >&2
  exit 1
}
MODELS_DIR="${MODELS_DIR:-$HOME/models}"               # all GGUFs live here, as <org>/<repo>/...
HOST="${HOST:-127.0.0.1}"                               # 0.0.0.0 to reach it from the LAN (then set API_KEY!)
PORT="${PORT:-8642}"
API_KEY="${API_KEY:-}"                                  # optional bearer token for the server
FIT_TARGET_DEFAULT="${FIT_TARGET_DEFAULT:-1536}"         # MiB VRAM --fit keeps free (desktop/browser grow)
