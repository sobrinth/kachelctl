#!/usr/bin/env bash
# Bigger context for the agent profile, with the KV cache on the GPU: what pays for it is moving ALL expert layers
# to RAM and letting the MoE cache (moe-cache-mib) decide which experts are worth VRAM.
#
# KV in system RAM (kv-offload = false) is out, measured 2026-12-16: 11.6 tok/s at 96k and 5.0 at 256k (GPU KV: 106),
# and 512k does not even load (4.7 GB of compute buffers). 512k does not fit on the GPU either (KV alone 12.5 GB).
#
# VRAM estimate behind the default cells (MiB): 4800 + ctx * 25/1024 + moe-cache-mib + (40 - n-cpu-moe) * 455.
# Today's 96k profile = 13.3 GB; the 40-layer default cells aim at or below that.
#
#   1. bench: the profile as configured, then every cell (CELLS = "ctx:n-cpu-moe:moe-cache-mib ...").
#   2. load gate, per context size, fastest cell first until one passes: a prompt filling 65% of the pool, then the
#      same conversation continued next to a second one (20%). The bench only sees 4k-token prompts, and CUDA
#      allocates lazily, so neither depth speed nor "it fits" shows up there.
#   3. prompt suite on the largest context that passed. No KLD run: KV type and placement stay as they are.
#
# Stops the running server and starts it again at the end (with its models.toml config). Refuses while a request is
# running (--force overrides), but an agent session between two requests looks idle: do not run it from a session that
# this server serves. Results: <config dir>/bench/<model>.jsonl; gate numbers: the summary at the end.
#
# Usage: scripts/tune-context.sh [--plan] [--yes] [--force]      --plan only prints the cells and their estimate
#        CELLS="262144:40:2048 262144:40:1024" scripts/tune-context.sh
set -euo pipefail

MODEL=${MODEL:-qwen4-abliterated-agent}
CELLS=${CELLS:-98304:40:6144 163840:40:4096 262144:40:2048 262144:40:1536 262144:38:1024}
REPS=${REPS:-3}
URL=http://127.0.0.1:8642           # the normal server, only to see whether it runs and is busy
TEST_PORT=${TEST_PORT:-8652}       # everything here is measured on this port, out of reach of the normal clients
MIN_FREE=${MIN_FREE:-500}          # MiB of VRAM that must stay free at the gate's peak (desktop included)
CORPUS_DIR=${CORPUS_DIR:-$HOME/.local/src/llama.cpp/src}   # long, non-repeating text (repeats would feed ngram-mod)
CONFIG=${KACHEL_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/kachelctl}   # the live config (harness.toml, bench/)
HISTORY=$CONFIG/bench/$MODEL.jsonl

log() { printf '\n=== %s ===\n' "$*"; }
fail() { printf '\nFAILED: %s\n' "$*" >&2; exit 1; }

PLAN=0 YES=0 FORCE=0
for arg in "$@"; do
    case $arg in
        --plan) PLAN=1 ;;
        --yes) YES=1 ;;
        --force) FORCE=1 ;;
        *) fail "unknown option $arg" ;;
    esac
done

# cell -> SETS, the kachelctl arguments
cell_sets() {
    local ctx ncmoe cache
    IFS=: read -r ctx ncmoe cache <<< "$1"
    [[ $ctx =~ ^[0-9]+$ && $ncmoe =~ ^[0-9]+$ && $cache =~ ^[0-9]+$ ]] || fail "bad cell '$1' (ctx:n-cpu-moe:cache)"
    SETS=(--set "ctx-size=$ctx" --set "n-cpu-moe=$ncmoe" --set "moe-cache-mib=$cache")
    ESTIMATE=$((4800 + ctx * 25 / 1024 + cache + (40 - ncmoe) * 455))
}

log "plan: $MODEL"
for cell in $CELLS; do
    cell_sets "$cell"
    kachelctl serve "$MODEL" --dry-run "${SETS[@]}" > /dev/null
    printf '%-20s ~%s MiB for llama-server\n' "$cell" "$ESTIMATE"
done
((PLAN)) && exit 0

BUSY=$(curl -fsS --max-time 5 "$URL/metrics" 2>/dev/null | awk '$1 == "llamacpp:requests_processing" {print $2}' || true)
if [[ -n $BUSY && $BUSY != 0 ]] && ! ((FORCE)); then
    fail "the server is working on $BUSY request(s); wait for them or pass --force"
fi
if ! ((YES)); then
    read -rp "This stops the running server until the end of the run. Continue? [y/N] " ans
    [[ $ans == [yY]* ]] || fail "aborted"
fi

OUT=$(mktemp -d "${TMPDIR:-/tmp}/tune-context.XXXXXX")
RUNNING=$(curl -fsS --max-time 5 "$URL/v1/models" 2>/dev/null | jq -r '.data[0].id // empty' || true)
MONITOR=
stop_monitor() {
    [[ -z $MONITOR ]] || { kill "$MONITOR" 2>/dev/null || true; wait "$MONITOR" 2>/dev/null || true; }
    MONITOR=
}
cleanup() {
    stop_monitor
    kachelctl stop > /dev/null 2>&1 || true
    if [[ -n $RUNNING ]]; then
        log "start $RUNNING again"
        unset KACHEL_CONFIG_DIR
        kachelctl start "$RUNNING" || true
    fi
    printf 'logs: %s\n' "$OUT"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

kachelctl stop || true

# Same config with another port: a client that keeps working in the background (opencode serve) otherwise sends its
# requests into the measurement as soon as a server answers on the normal port (2026-12-16: half the speed).
mkdir "$OUT/config"
ln -s "$CONFIG"/* "$OUT/config/"
rm "$OUT/config/harness.toml"
sed -E "s/^port = [0-9]+/port = $TEST_PORT/" "$CONFIG/harness.toml" > "$OUT/config/harness.toml"
grep -q "^port = $TEST_PORT" "$OUT/config/harness.toml" || fail "no port setting found in harness.toml"
export KACHEL_CONFIG_DIR=$OUT/config
URL=http://127.0.0.1:$TEST_PORT

# --- 1. bench -------------------------------------------------------------------------------------------------------
records() { if [[ -f $HISTORY ]]; then wc -l < "$HISTORY"; else echo 0; fi; }

# prints the mean speed of the new record, nothing if the variant failed
bench() {
    local before
    before=$(records)
    kachelctl bench "$MODEL" --reps "$REPS" "$@" >&2 || true
    (($(records) > before)) || return 0
    tail -n 1 "$HISTORY" | jq -r 'select(.failed == null) | .result | (.tg + .tg_code) / 2 * 10 | round / 10'
    # reps normally agree within 2%; more means something else used the machine
    if tail -n 1 "$HISTORY" | jq -e '.result // empty | .tg_stdev > .tg * 0.1 or .tg_code_stdev > .tg_code * 0.1' \
        > /dev/null; then
        echo ">>> NOISY: the reps differ by more than 10%, do not trust this record" | tee -a "$OUT/summary" >&2
    fi
}

log "bench: as configured"
speed=$(bench)
printf '%-20s bench %s tok/s\n' "as configured" "${speed:-FAILED}" | tee -a "$OUT/summary"
: > "$OUT/ranking"
for cell in $CELLS; do
    log "bench: $cell"
    cell_sets "$cell"
    speed=$(bench "${SETS[@]}")
    printf '%-20s bench %s tok/s\n' "$cell" "${speed:-FAILED}" | tee -a "$OUT/summary"
    [[ -z $speed ]] || printf '%s %s %s\n' "${cell%%:*}" "$speed" "$cell" >> "$OUT/ranking"
done

# --- 2. load gate ---------------------------------------------------------------------------------------------------
# request <name> <first token> <token count>: raw completion of a corpus slice, timings to $OUT/<name>.json
request() {
    jq -c --argjson from "$2" --argjson n "$3" \
        '{prompt: .tokens[$from:$from + $n], n_predict: 512, ignore_eos: true, cache_prompt: true}' \
        "$OUT/tokens.json" > "$OUT/$1.request"
    curl -fsS --max-time 900 -H 'Content-Type: application/json' -d "@$OUT/$1.request" "$URL/completion" \
        > "$OUT/$1.json" && jq -e '.timings.predicted_n > 0' "$OUT/$1.json" > /dev/null
}

report() {
    jq -r --arg name "$1" '.timings | "  \($name): prompt \(.prompt_n) tok @ \(.prompt_per_second | round) tok/s" +
        " (\(.cache_n // 0) cached), output \(.predicted_per_second * 10 | round / 10) tok/s"' "$OUT/$1.json"
}

gate() {
    local cell=$1 ctx=${1%%:*} deep side rc=0 total peak p1 p2
    deep=$((ctx * 65 / 100)) side=$((ctx * 20 / 100))
    cell_sets "$cell"
    while :; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits || true
        sleep 0.5
    done > "$OUT/vram.log" &
    MONITOR=$!
    if kachelctl start "$MODEL" "${SETS[@]}"; then
        if [[ ! -s $OUT/tokens.json ]]; then
            cat "$CORPUS_DIR"/*.cpp > "$OUT/corpus.txt"
            head -c 1500000 "$OUT/corpus.txt" | jq -Rs '{content: .}' > "$OUT/corpus.json"
            curl -fsS --max-time 120 -H 'Content-Type: application/json' -d "@$OUT/corpus.json" "$URL/tokenize" \
                > "$OUT/tokens.json" || fail "tokenize request failed"
        fi
        (($(jq '.tokens | length' "$OUT/tokens.json") >= deep + side)) || fail "corpus too short: $CORPUS_DIR"
        if request deep 0 "$deep"; then
            report deep
            request deep-again 0 "$deep" & p1=$!
            request side "$deep" "$side" & p2=$!
            wait "$p1" || rc=1
            wait "$p2" || rc=1
            ((rc)) || { report deep-again; report side; }
        else
            rc=1
        fi
        kachelctl stop || true
    else
        rc=1
    fi
    stop_monitor
    total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
    peak=$(sort -n "$OUT/vram.log" | tail -n 1)
    printf '  VRAM peak %s of %s MiB\n' "$peak" "$total"
    ((rc == 0)) || { echo "  a request or the start failed (journalctl --user -u kachelctl-serve)"; return 1; }
    ((total - peak >= MIN_FREE)) || { echo "  less than $MIN_FREE MiB left"; return 1; }
}

WINNER=
for ctx in $(cut -d' ' -f1 "$OUT/ranking" | sort -nu); do
    for cell in $(awk -v c="$ctx" '$1 == c' "$OUT/ranking" | sort -k2,2nr | cut -d' ' -f3); do
        log "load gate: $cell"
        # no pipe around gate: it would run in a subshell and the EXIT trap could not stop its monitor
        if gate "$cell" > "$OUT/gate.log"; then verdict=PASS; else verdict=FAIL; fi
        { printf '%-20s gate %s\n' "$cell" "$verdict"; cat "$OUT/gate.log"; } | tee -a "$OUT/summary"
        if [[ $verdict == PASS ]]; then
            WINNER=$cell
            break
        fi
    done
done

# --- 3. quality -----------------------------------------------------------------------------------------------------
if [[ -n $WINNER ]]; then
    log "prompt suite: $WINNER"
    cell_sets "$WINNER"
    kachelctl quality "$MODEL" --prompts "${SETS[@]}" || echo ">>> the prompt suite failed, see above"
fi

log "summary"
cat "$OUT/summary"
printf '\nlargest context that passed the gate: %s\n' "${WINNER:-none}"
echo "To adopt it: capabilities.context, n-cpu-moe and moe-cache-mib in models.toml, limit.context in opencode.json,"
echo "and a section in docs/tuning/qwen4.md."
