#!/usr/bin/env bash
# Automated tuning for a model from models.toml. Runs unattended (about 1-2 h, --quick about 40 min) and writes
#   docs/tuning/<model>/<date>/{summary.md, bench.jsonl, server.jsonl, quality/, decisions.txt, logs}
# It never changes models.toml: summary.md ends with suggested [models.<id>.args] lines for you to copy.
# Servers are started with `kachelctl serve <model> --set ...`, so everything not tuned comes from models.toml.
#
#   scripts/autotune.sh                      # model qwen4, all stages
#   scripts/autotune.sh qwen4 --quick        # fewer variants, 2 repetitions
#   scripts/autotune.sh qwen4 --stages 3,4   # only server + quality stages (needs NC= UB= env, see below)
#   scripts/autotune.sh qwen4 --moe-cache    # additionally run llama.cpp's moe-cache-tune.py (experimental)
#
# Stages:
#   1  llama-bench: GPU/CPU split (n-cpu-moe) x prompt batch (ubatch), descending until it no longer fits
#   2  llama-bench: threads / pinning to the V-cache CCD, then memory modes (lazy-mode, load-mode)
#   3  real server: automatic split (--fit) vs pinned split, then MTP on/off; prompt-cache check
#   4  quality prompts (prompts/quality.toml) on the winning config, auto-graded where possible
#   5  context size: for CTX_LIST x KV_LIST find the tightest split that survives a real server under load,
#      plus generation speed at increasing depth; recommends the largest context >= CTX_MIN (128k) within
#      CTX_TOLERANCE (10%) of the fastest; if none is, the fastest at CTX_MIN. The suggested split adds
#      CTX_MARGIN (1) layer to the tightest one that survived (the edge flips with desktop VRAM use).
#      Skipping stage 3: pass NC, UB and MTP_ON=1 if MTP is used.
#      (opt-in: --stages 1,2,3,4,5 or e.g. NC=24 UB=2048 ... --stages 5)
# Before starting: stop any running server, close VRAM-heavy apps (browser), don't use the PC meanwhile.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"

PROFILE="${1:-qwen4}"; [ $# -gt 0 ] && shift   # model id
QUICK=0; STAGES="1,2,3,4"; MOE_CACHE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1 ;;
    --stages) STAGES="$2"; shift ;;
    --moe-cache) MOE_CACHE=1 ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done
has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }

REPS="${REPS:-$([ $QUICK = 1 ] && echo 2 || echo 3)}"
UB_LIST="${UB_LIST:-$([ $QUICK = 1 ] && echo "512 2048" || echo "512 2048 4096")}"
NCMOE_START="${NCMOE_START:-36}"   # first n-cpu-moe tried (Qwen4 has 40 layers); descends from here
NCMOE_STEP="${NCMOE_STEP:-4}"      # step while descending; the last gap is refined by 2
LIB=(python3 -I "$HERE/scripts/autotune_lib.py")
PROMPTS="$HERE/prompts/quality.toml"
LONGFILE="$HERE/CHECKLIST.md"      # ~5k tokens of text for the prompt-processing / prompt-cache test

# ---- model (resolved by kachelctl; env vars win, see config.sh load_model) ------------------------
load_model "$PROFILE"
URL="http://$HOST:$PORT"
for b in llama-bench llama-server; do
  [ -x "$LLAMA_BIN/$b" ] || { echo "$b missing - run kachelctl build"; exit 1; }
done
if curl -sf -m 2 "$URL/health" >/dev/null 2>&1; then
  echo "Something is already serving on $URL - stop it first (it also holds VRAM)."; exit 1
fi

OUT="${TUNE_DIR:-$HERE/docs/tuning}/$PROFILE/$(date +%Y-%m-%d_%H%M)"
mkdir -p "$OUT"
RESULTS="$OUT/bench.jsonl"; SERVER="$OUT/server.jsonl"; DECISIONS="$OUT/decisions.txt"
exec > >(tee -a "$OUT/autotune.log") 2>&1
note() { echo "$*" | tee -a "$DECISIONS"; }
echo "== autotune $PROFILE -> $OUT (stages $STAGES, reps $REPS)"

# ---- context of this run (for comparing runs later) ----------------------------------------------
read_sys() { cat "$1" 2>/dev/null || echo "n/a"; }
jq -n \
  --arg profile "$PROFILE" --arg date "$(date -Iseconds)" --arg model "$MODEL" \
  --arg llama "$("$LLAMA_BIN/llama-server" --version 2>&1 | grep -m1 -i 'version' || echo n/a)" \
  --arg driver "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || echo n/a)" \
  --arg vram_free "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader 2>/dev/null || echo n/a)" \
  --arg power_limit "$(nvidia-smi --query-gpu=power.limit --format=csv,noheader 2>/dev/null || echo n/a)" \
  --arg governor "$(read_sys /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" \
  --arg epp "$(read_sys /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)" \
  --arg x3d_mode "$(cat /sys/bus/platform/drivers/amd_x3d_vcache/*/amd_x3d_mode 2>/dev/null || echo n/a)" \
  --arg kernel "$(uname -r)" --arg reps "$REPS" \
  '$ARGS.named' > "$OUT/context.json"

# ---- llama-bench helper: one configuration per call (llama-bench aborts the whole sweep on OOM) ----
mem_args() {  # mem_args LAZY_MODE LOAD_MODE -> llama.cpp flags (empty values = default)
  [ -n "${1:-}" ] && printf -- "-lzm %s " "$1"
  [ -n "${2:-}" ] && printf -- "-lm %s " "$2"
  return 0
}
# ---- GPU must be free: a leftover llama-server (or one still unpinning its RAM) silently skews every result
gpu_llama_pids() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -E 'llama-' | cut -d, -f1; }
wait_gpu_free() {  # wait_gpu_free [seconds]: wait until no llama process holds VRAM
  local t="${1:-120}"
  for _ in $(seq "$t"); do [ -z "$(gpu_llama_pids)" ] && return 0; sleep 1; done
  echo "!! llama process(es) still on the GPU after ${t}s: $(gpu_llama_pids | tr '\n' ' ')" >&2; return 1
}
if ! wait_gpu_free 30; then
  echo "!! stop the running llama-server first (nvidia-smi shows it), then re-run autotune" >&2; exit 1
fi

bench_one() {  # bench_one TAG [llama-bench args...]; env BENCH_META = JSON merged into failure rows
  local tag="$1"; shift
  local tmp; tmp="$(mktemp)"
  wait_gpu_free || true
  echo "[bench] $tag: $*"
  if timeout 1800 "$LLAMA_BIN/llama-bench" -m "$MODEL" -fa 1 -p 4096 -n 128 -r "$REPS" -o jsonl "$@" \
       >"$tmp" 2>>"$OUT/bench-stderr.log" && [ -s "$tmp" ]; then
    jq -c --arg tag "$tag" '. + {tag: $tag}' "$tmp" >> "$RESULTS"
    jq -r '"        \(if .n_gen > 0 then "tg" else "pp" end) \(.avg_ts | floor) tok/s"' "$tmp"
    rm -f "$tmp"; return 0
  fi
  echo "        -> failed (most likely does not fit in VRAM)"
  jq -nc --arg tag "$tag" --arg args "$*" --argjson meta "${BENCH_META:-{\}}" \
    '$meta + {tag: $tag, failed: true, args: $args}' >> "$RESULTS"
  rm -f "$tmp"; return 1
}
batch_for() { echo $(( $1 > 4096 ? $1 : 4096 )); }

# ---- stage 1: split x ubatch -------------------------------------------------------------------------
if has_stage 1; then
  echo "== stage 1: n-cpu-moe x ubatch"
  for ub in $UB_LIST; do
    n=$NCMOE_START; last_ok=""
    while [ "$n" -ge 0 ]; do
      # shellcheck disable=SC2046
      if BENCH_META="{\"n_cpu_moe\":$n,\"n_ubatch\":$ub}" bench_one "split-n$n-ub$ub" \
           -ngl 999 -ncmoe "$n" -ub "$ub" -b "$(batch_for "$ub")" -t 16 $(mem_args "$LAZY_MODE" "$LOAD_MODE"); then
        last_ok=$n; n=$((n - NCMOE_STEP))
      else
        break
      fi
    done
    # refine the gap between the last value that fit and the first that didn't
    if [ -n "$last_ok" ] && [ "$n" -ge 0 ] && [ "$NCMOE_STEP" -gt 2 ]; then
      m=$((last_ok - 2))
      # shellcheck disable=SC2046
      [ "$m" -gt "$n" ] && { BENCH_META="{\"n_cpu_moe\":$m,\"n_ubatch\":$ub}" bench_one "split-n$m-ub$ub" \
        -ngl 999 -ncmoe "$m" -ub "$ub" -b "$(batch_for "$ub")" -t 16 $(mem_args "$LAZY_MODE" "$LOAD_MODE") || true; }
    fi
  done
  read -r NC UB < <("${LIB[@]}" pick-split "$RESULTS")
  note "# stage 1: best split n-cpu-moe=$NC, ubatch=$UB (llama-bench at empty context)"
else
  NC="${NC:?stage 1 skipped: set NC=<n-cpu-moe>}"; UB="${UB:?stage 1 skipped: set UB=<ubatch>}"
fi
B="$(batch_for "$UB")"

# ---- stage 2: threads/pinning, then memory modes ------------------------------------------------------
THREADS_BEST=16; PIN_ARGS=(); LZ="$LAZY_MODE"; LM="$LOAD_MODE"
if has_stage 2; then
  echo "== stage 2a: threads / pinning"
  common=(-ngl 999 -ncmoe "$NC" -ub "$UB" -b "$B")
  # shellcheck disable=SC2046
  bench_one threads-16 "${common[@]}" -t 16 $(mem_args "$LZ" "$LM") || true
  read -r VMASK OMASK NPER < <("${LIB[@]}" cpumasks) || true
  if [ -n "${VMASK:-}" ]; then
    BOTH="$(printf '0x%x' $((VMASK | OMASK)))"
    # shellcheck disable=SC2046
    {
      bench_one "threads-$NPER-vcache" "${common[@]}" -t "$NPER" -C "$VMASK" --cpu-strict 1 $(mem_args "$LZ" "$LM") || true
      bench_one "threads-$NPER-otherccd" "${common[@]}" -t "$NPER" -C "$OMASK" --cpu-strict 1 $(mem_args "$LZ" "$LM") || true
      [ $QUICK = 1 ] || bench_one "threads-16-strict" "${common[@]}" -t 16 -C "$BOTH" --cpu-strict 1 $(mem_args "$LZ" "$LM") || true
    }
  fi
  BEST_T="$("${LIB[@]}" pick-tag "$RESULTS" threads)"
  case "$BEST_T" in
    *-vcache)   THREADS_BEST=$NPER; PIN_ARGS=(-C "$VMASK" --cpu-strict 1) ;;
    *-otherccd) THREADS_BEST=$NPER; PIN_ARGS=(-C "$OMASK" --cpu-strict 1) ;;
    *-strict)   THREADS_BEST=16;    PIN_ARGS=(-C "$BOTH" --cpu-strict 1) ;;
    *)          THREADS_BEST=16 ;;
  esac
  note "# stage 2a: best threads variant: $BEST_T"

  if [ $QUICK = 0 ]; then
    echo "== stage 2b: memory modes"
    tcommon=("${common[@]}" -t "$THREADS_BEST" "${PIN_ARGS[@]}")
    # shellcheck disable=SC2046
    ALT_LM="$([ "$LM" = none ] && echo mmap || echo none)"
    # shellcheck disable=SC2046
    {
      bench_one mem-base "${tcommon[@]}" $(mem_args "$LZ" "$LM") || true
      [ "$LZ" = off ] || bench_one mem-lazy-off "${tcommon[@]}" $(mem_args off "$LM") || true
      bench_one "mem-load-$ALT_LM" "${tcommon[@]}" $(mem_args "$LZ" "$ALT_LM") || true
    }
    BEST_M="$("${LIB[@]}" pick-tag "$RESULTS" mem)"
    case "$BEST_M" in
      mem-lazy-off) LZ=off ;;
      mem-load-*)   LM="${BEST_M#mem-load-}" ;;
    esac
    note "# stage 2b: best memory mode: $BEST_M"
  fi
  # control: re-run the winning config; a large difference means the measurements are noisy
  REF_TAG="${BEST_M:-$BEST_T}"
  # shellcheck disable=SC2046
  bench_one control "${common[@]}" -t "$THREADS_BEST" "${PIN_ARGS[@]}" $(mem_args "$LZ" "$LM") || true
  read -r REF_TG _ < <("${LIB[@]}" score-tag "$RESULTS" "$REF_TAG")
  read -r CTL_TG _ < <("${LIB[@]}" score-tag "$RESULTS" control)
  DRIFT="$(python3 -I -c 'import sys; a,b=map(float,sys.argv[1:]); print(f"{abs(b-a)/a*100:.1f}" if a else "n/a")' "$REF_TG" "$CTL_TG")"
  note "# stage 2: control re-run of $REF_TAG: $CTL_TG vs $REF_TG tok/s (drift ${DRIFT}%)"
  python3 -I -c 'import sys; sys.exit(0 if sys.argv[1]!="n/a" and float(sys.argv[1])>5 else 1)' "$DRIFT" \
    && note "# WARNING: drift >5% - stage 1/2 differences below that size are noise; re-run before deciding"
fi

# ---- server helpers ----------------------------------------------------------------------------------
SRV_PID=""
stop_server() {
  [ -n "$SRV_PID" ] || return 0
  kill -INT "$SRV_PID" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.5; done
  kill -9 "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  SRV_PID=""
}
trap stop_server EXIT
# set_args VAR=value...: the variant's settings as `kachelctl serve --set` overrides (empty = remove the arg).
set_args() {
  local kv var val
  for kv in "$@"; do
    var="${kv%%=*}"; val="${kv#*=}"
    case "$var" in
      N_CPU_MOE) echo "--set"; echo "n-cpu-moe=$val" ;;   # empty: --fit decides the split
      UBATCH)    echo "--set"; echo "ubatch-size=$val" ;;
      BATCH)     echo "--set"; echo "batch-size=$val" ;;
      THREADS)   echo "--set"; echo "threads=$val" ;;
      LAZY_MODE) echo "--set"; echo "lazy-mode=$val" ;;
      LOAD_MODE) echo "--set"; echo "load-mode=$val" ;;
      CTX)       echo "--set"; echo "ctx-size=$val" ;;
      KV_TYPE)   echo "--set"; echo "cache-type-k=${val%/*}"; echo "--set"; echo "cache-type-v=${val#*/}" ;;
      MTP) if [ "$val" = 1 ]; then printf '%s\n' --set spec-type=draft-mtp --set spec-draft-n-max="${MTP_DRAFT:-2}"
           else printf '%s\n' --set spec-type= --set spec-draft-n-max=; fi ;;
      *) echo "autotune: no --set mapping for $var" >&2; return 1 ;;
    esac
  done
}
start_server() {  # start_server VARIANT [VAR=value...] ; returns 1 if it dies or never gets healthy
  local variant="$1"; shift
  local sets
  mapfile -t sets < <(set_args "$@") || return 1
  wait_gpu_free || true
  echo "[server] $variant: $*"
  kachelctl serve "$PROFILE" "${sets[@]}" -- "${PIN_ARGS[@]}" > "$OUT/server-$variant.log" 2>&1 &
  SRV_PID=$!
  for _ in $(seq 900); do
    curl -sf -m 2 "$URL/health" >/dev/null 2>&1 && return 0
    kill -0 "$SRV_PID" 2>/dev/null || { SRV_PID=""; echo "        -> server exited (see server-$variant.log)"; return 1; }
    sleep 1
  done
  echo "        -> not healthy after 15 min"; stop_server; return 1
}
measure() {  # measure VARIANT -> prints mean tg tok/s, appends row to server.jsonl
  "${LIB[@]}" measure "$URL" "$1" "$SERVER" "$PROMPTS" "$LONGFILE" "$REPS"
}
server_failed() {
  jq -nc --arg v "$1" --arg r "${2:-failed to start}" '{variant: $v, failed: true, reason: $r}' >> "$SERVER"
}
# run_variant VARIANT [VAR=value...]: start, measure under load, stop. Prints tg tok/s.
# Returns 1 if the server does not start OR crashes during the measurement (e.g. CUDA buffers such as the
# cuBLAS workspace are allocated lazily on first use, so "it started" does not mean "it fits").
run_variant() {
  local v="$1"; shift
  if ! start_server "$v" "$@" >&2; then server_failed "$v" "failed to start"; return 1; fi
  local tg
  if ! tg="$(measure "$v")"; then
    echo "        -> crashed under load (see server-$v.log)" >&2
    stop_server; server_failed "$v" "crashed under load"; return 1
  fi
  stop_server
  echo "$tg"
}
gt() { python3 -I -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) * float(sys.argv[3]) else 1)" "$@"; }

ENV_BASE=(UBATCH="$UB" BATCH="$B" THREADS="$THREADS_BEST" LAZY_MODE="$LZ" LOAD_MODE="$LM" MTP=0)
FINAL_NCMOE="${N_CPU_MOE:-}"     # models.toml value unless stage 3 decides (empty = --fit)
MTP_FINAL="${MTP_ON:-${MTP:-0}}" # models.toml value unless stage 3 decides; MTP_ON overrides

# ---- stage 3: real server ------------------------------------------------------------------------------
if has_stage 3; then
  echo "== stage 3: server: --fit vs pinned split, then MTP"
  TG_FIT=0; TG_PIN=0; FINAL_NCMOE=""; MTP_FINAL=0
  # what --fit will choose (not visible in the server log at default verbosity)
  # shellcheck disable=SC2046
  wait_gpu_free || true
  "$LLAMA_BIN/llama-fit-params" -m "$MODEL" -c "${CTX:-65536}" -ub "$UB" -b "$B" -fitt "${FIT_TARGET_DEFAULT:-1536}" \
    $(mem_args "$LZ" "$LM") > "$OUT/fit-choice.txt" 2>&1 || true
  TG_FIT="$(run_variant fit "${ENV_BASE[@]}" N_CPU_MOE=)" || TG_FIT=0

  # llama-bench fitted at an empty context; the real context needs room: step up until it survives load
  PIN_N="$NC"
  for pn in "$NC" "$((NC + 2))" "$((NC + 4))"; do
    if TG_PIN="$(run_variant "pinned-n$pn" "${ENV_BASE[@]}" N_CPU_MOE="$pn")"; then PIN_N="$pn"; break; fi
    TG_PIN=0
  done
  if gt "$TG_PIN" "$TG_FIT" 1.05; then
    FINAL_NCMOE="$PIN_N"; note "# stage 3: pinned n-cpu-moe=$PIN_N ($TG_PIN tok/s) beats --fit ($TG_FIT tok/s) by >5%"
  else
    note "# stage 3: keep --fit ($TG_FIT tok/s); pinned n-cpu-moe=$PIN_N gave $TG_PIN tok/s"
  fi
  TG_BEST="$( [ -n "$FINAL_NCMOE" ] && echo "$TG_PIN" || echo "$TG_FIT")"

  # MTP needs extra VRAM (draft context, buffers, lazily allocated cuBLAS workspace): with a pinned split,
  # retry with more CPU layers, finally with --fit (which accounts for the draft context)
  MTP_TRIES=()
  [ -n "$FINAL_NCMOE" ] && MTP_TRIES+=("$FINAL_NCMOE" "$((FINAL_NCMOE + 2))" "$((FINAL_NCMOE + 4))" "$((FINAL_NCMOE + 6))")
  MTP_TRIES+=("")
  MTP_DONE=0
  for mn in "${MTP_TRIES[@]}"; do
    v="mtp-${mn:+n$mn}"; [ -z "$mn" ] && v="mtp-fit"
    if TG_MTP="$(run_variant "$v" "${ENV_BASE[@]}" N_CPU_MOE="$mn" MTP=1)"; then
      MTP_DONE=1
      if gt "$TG_MTP" "$TG_BEST" 1.03; then
        MTP_FINAL=1; FINAL_NCMOE="$mn"; note "# stage 3: MTP on ($v): $TG_MTP vs $TG_BEST tok/s"
      else
        note "# stage 3: MTP off: $v gave $TG_MTP vs $TG_BEST tok/s without MTP"
      fi
      break
    fi
  done
  [ $MTP_DONE = 1 ] || note "# stage 3: MTP did not run with any split (see server-mtp-*.log)"
fi

# ---- stage 4: quality ------------------------------------------------------------------------------------
if has_stage 4; then
  echo "== stage 4: quality prompts"
  if start_server final "${ENV_BASE[@]}" N_CPU_MOE="$FINAL_NCMOE" MTP="$MTP_FINAL"; then
    "${LIB[@]}" quality "$URL" "$OUT/quality" "$PROMPTS" || echo "quality run failed"
    stop_server
  fi
fi

# ---- stage 5: context size --------------------------------------------------------------------------------
CTX_PICK=""
if has_stage 5; then
  echo "== stage 5: context size"
  CTX_LIST="${CTX_LIST:-65536 131072 262144}"
  KV_LIST="${KV_LIST:-f16 q8_0}"
  N_REF="${FINAL_NCMOE:-$NC}"
  CTXJ="$OUT/ctx.jsonl"
  # 5a: generation/prompt speed at increasing depth (how much a filling context slows things down)
  # shellcheck disable=SC2046
  # (q8_0 KV and 3 more CPU layers so a 128k-deep cache fits; the trend matters here, not the absolute value)
  bench_one depth -ngl 999 -ncmoe "$((N_REF + 3))" -ub "$UB" -b "$B" -t "$THREADS_BEST" "${PIN_ARGS[@]}" \
    -ctk q8_0 -ctv q8_0 -d "${DEPTHS:-0,16384,65536,126976}" $(mem_args "$LZ" "$LM") || true

  # 5b: per context size and KV type: --fit's estimate as a starting point, then the tightest pinned split
  # that survives a real server under load (speed prompts + long prompt)
  for ctx in $CTX_LIST; do
    for kv in $KV_LIST; do
      fp="$OUT/fit-c$ctx-$kv.txt"
      wait_gpu_free || true
      # shellcheck disable=SC2046
      "$LLAMA_BIN/llama-fit-params" -m "$MODEL" -c "$ctx" -ub "$UB" -b "$B" -ctk "$kv" -ctv "$kv" \
        -fitt "${FIT_TARGET_DEFAULT:-1536}" $(mem_args "$LZ" "$LM") > "$fp" 2>&1 || true
      read -r FIT_L FIT_NGL < <("${LIB[@]}" fit-layers "$fp")
      if [ "$FIT_L" = fail ]; then
        note "# stage 5: ctx=$ctx kv=$kv: llama-fit-params failed (see $(basename "$fp"))"; continue
      fi
      # observed (run 2334, MTP on): the tightest split that survives load is fit's estimate -1..+2
      start="$(python3 -I -c 'import sys, math; print(max(0, math.floor(float(sys.argv[1])) - 1))' "$FIT_L")"
      ok=0
      for n in $(seq "$start" $((start + 6))); do
        v="ctx$ctx-$kv-n$n"
        if TG="$(run_variant "$v" "${ENV_BASE[@]}" MTP="$MTP_FINAL" CTX="$ctx" KV_TYPE="$kv" N_CPU_MOE="$n")"; then
          jq -nc --argjson ctx "$ctx" --arg kv "$kv" --argjson fit "$FIT_L" --arg ngl "$FIT_NGL" --argjson n "$n" \
            --arg v "$v" --argjson tg "$TG" '{ctx:$ctx, kv:$kv, fit_layers:$fit, fit_ngl:$ngl, n:$n, variant:$v, tg:$tg}' >> "$CTXJ"
          ok=1; break
        fi
      done
      [ $ok = 1 ] || note "# stage 5: ctx=$ctx kv=$kv: no split from $start to $((start + 6)) survived"
    done
  done
  if [ -s "$CTXJ" ] && read -r PC_CTX PC_KV PC_N PC_TG < <("${LIB[@]}" pick-ctx "$CTXJ" "${CTX_TOLERANCE:-0.10}" "${CTX_MIN:-131072}"); then
    CTX_PICK=1
    note "# stage 5: largest context >= ${CTX_MIN:-131072} within ${CTX_TOLERANCE:-0.10} of the best speed: ctx=$PC_CTX kv=$PC_KV n-cpu-moe=$PC_N ($PC_TG tok/s)"
  fi
fi

# ---- optional: llama.cpp's MoE-cache tuner -----------------------------------------------------------------
if [ $MOE_CACHE = 1 ] && [ -f "$LLAMA_SRC/scripts/moe-cache-tune.py" ]; then
  echo "== optional: moe-cache-tune.py (experimental, see $LLAMA_SRC/docs/moe-cache.md)"
  python3 "$LLAMA_SRC/scripts/moe-cache-tune.py" -- "$LLAMA_BIN/llama-server" -m "$MODEL" -c "${CTX:-65536}" \
    -ngl 999 --n-cpu-moe "${FINAL_NCMOE:-$NC}" -ub "$UB" -b "$B" -t "$THREADS_BEST" "${PIN_ARGS[@]}" \
    > "$OUT/moe-cache.txt" 2>&1 || echo "moe-cache-tune failed (see moe-cache.txt)"
fi

# ---- suggested models.toml lines ------------------------------------------------------------------------
{
  echo
  echo "# --- suggested lines for [models.$PROFILE.args] in models.toml ---"
  echo "ubatch-size = $UB"
  echo "batch-size = $B"
  echo "threads = $THREADS_BEST"
  if [ ${#PIN_ARGS[@]} -gt 0 ]; then echo "cpu-mask = \"${PIN_ARGS[1]}\""; echo "cpu-strict = 1"; fi
  [ "$LZ" != "$LAZY_MODE" ] && echo "lazy-mode = \"$LZ\""
  [ "$LM" != "$LOAD_MODE" ] && echo "load-mode = \"$LM\""
  if ! has_stage 3; then echo "# n-cpu-moe: stage 3 not run"
  elif [ -n "$FINAL_NCMOE" ]; then echo "n-cpu-moe = $FINAL_NCMOE"; else echo "# no n-cpu-moe (--fit decides the split)"; fi
  if [ "$MTP_FINAL" = 1 ]; then echo "spec-type = \"draft-mtp\""; echo "spec-draft-n-max = ${MTP_DRAFT:-2}"
  else echo "# no spec-type (MTP off)"; fi
  if [ -n "$CTX_PICK" ]; then
    echo "# context (stage 5): use these instead of the n-cpu-moe above for the long-context setup"
    echo "# capabilities.context = $PC_CTX"
    echo "cache-type-k = \"${PC_KV%/*}\""
    echo "cache-type-v = \"${PC_KV#*/}\""
    echo "n-cpu-moe = $((PC_N + ${CTX_MARGIN:-1}))   # tightest surviving split $PC_N + ${CTX_MARGIN:-1} layer(s) VRAM margin"
  fi
} >> "$DECISIONS"
"${LIB[@]}" report "$OUT"
echo "== done. Read $OUT/summary.md"
