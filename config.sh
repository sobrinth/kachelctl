# Shared settings for the remaining scripts (bench, autotune, kv-compare). Server, models and their args come
# from kachelctl (harness.toml, models.toml): see load_model.
_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KACHELCTL="${KACHELCTL:-$(command -v kachelctl || echo "$_repo/target/release/kachelctl")}"
kachelctl() { "$KACHELCTL" --config-dir "$_repo" "$@"; }
LLAMA_SRC="${LLAMA_SRC:-$HOME/.local/src/llama.cpp}"   # llama.cpp git checkout (docs, helper scripts)
# llama.cpp binaries: the build pinned in kachel.lock (`kachelctl build`), unless LLAMA_BIN is set.
[ -n "${LLAMA_BIN:-}" ] || LLAMA_BIN="$(kachelctl bin 2>/dev/null || true)"
require_llama_bin() {
  [ -x "${LLAMA_BIN:-}/llama-server" ] && return
  echo "no llama.cpp build: install kachelctl (cargo install --path crates/kachelctl), then run: kachelctl build" >&2
  exit 1
}
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
FIT_TARGET_DEFAULT="${FIT_TARGET_DEFAULT:-1536}"         # MiB VRAM --fit keeps free (harness.toml fit_target_mib)

# load_model ID: the model's resolved settings (what `kachelctl serve ID` would start) as shell variables.
# A variable already set in the environment wins, also when empty (N_CPU_MOE= means --fit).
#   MODEL (first file)  CTX  KV_TYPE (k/v)  UBATCH  BATCH  THREADS  N_CPU_MOE  LAZY_MODE  LOAD_MODE
#   MTP (0/1)  HOST  PORT
load_model() {
  local json vars
  json="$(kachelctl serve --dry-run --json "$1")" || exit 1
  vars="$(jq -r '
    def arg($k): .args[$k] // "" | tostring;
    def after($f): (.argv | index($f)) as $i | if $i then .argv[$i + 1] else "" end;
    [ ["MODEL", .files[0]], ["CTX", arg("ctx-size")],
      ["KV_TYPE", "\(.args["cache-type-k"] // "f16")/\(.args["cache-type-v"] // "f16")"],
      ["UBATCH", arg("ubatch-size")], ["BATCH", arg("batch-size")], ["THREADS", arg("threads")],
      ["N_CPU_MOE", arg("n-cpu-moe")], ["LAZY_MODE", arg("lazy-mode")], ["LOAD_MODE", arg("load-mode")],
      ["MTP", (if .args["spec-type"] == "draft-mtp" then "1" else "0" end)],
      ["HOST", after("--host")], ["PORT", after("--port")] ]
    | .[] | "[ -n \"${\(.[0])+x}\" ] || \(.[0])=\(.[1] | @sh)"' <<<"$json")" || exit 1
  eval "$vars"
  [ -f "$MODEL" ] || { echo "model missing: $MODEL (kachelctl pull $1)" >&2; exit 1; }
}
