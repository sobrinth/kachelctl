#!/usr/bin/env bash
# Tune an agent-profile model (default: qwen4-abliterated-agent): baseline + n-cpu-moe sweep on a
# real server (bench), a two-concurrent-request load with VRAM peak, then the prompt suite.
# Results land in <config dir>/bench/<model>.jsonl; the printout is the raw material for docs/tuning/qwen4.md.
#
# WARNING: kachelctl bench refuses to run while a llama process holds VRAM, so this stops the
# running server first. If that server is the one an agent session is talking to, it dies.
# Run it from a plain terminal, not from inside the session it serves.
#
# Usage:   scripts/tune-agent.sh [--yes]
#          SWEEP=28,29,30 REPS=3 scripts/tune-agent.sh   MODEL=other-agent scripts/tune-agent.sh
set -euo pipefail

MODEL=${MODEL:-qwen4-abliterated-agent}
SWEEP=${SWEEP:-28,29,30,31}
REPS=${REPS:-3}

log() { printf '\n=== %s ===\n' "$*"; }
fail() { printf '\nFAILED: %s\n' "$*" >&2; exit 1; }

if [[ "${1:-}" != "--yes" ]]; then
    printf 'This stops the running kachelctl server (kachelctl stop) and takes minutes per bench variant.\n'
    printf 'Continue? [y/N] '
    read -r ans
    [[ "$ans" == [yY]* ]] || fail "aborted"
fi

log "check"
kachelctl check

log "stop any running server"
kachelctl stop || true

log "bench: baseline + sweep n-cpu-moe=$SWEEP (--reps $REPS)"
kachelctl bench "$MODEL" --sweep "n-cpu-moe=$SWEEP" --reps "$REPS" || \
    echo ">>> sweep ended with a failure: a variant OOM'd (at load OR on the first request — cuBLAS\n>>> workspaces are lazy, so 'it started' is not 'it fits'). Treat that variant as failed,\n>>> the one below it is the limit."

log "start $MODEL for the concurrent test (cold load takes minutes)"
kachelctl start "$MODEL"

# ~real text, several repo docs concatenated; both requests get the same document (like two
# sessions opening the same files), plus a question. Size the prompts so both slots fill.
PROMPT_FILE=$(mktemp)
LOGDIR=$(mktemp -d)
{
    find docs README.md CHECKLIST.md -name '*.md' -print0 | xargs -0 cat
    printf '\n\nIn two sentences: what is this repository?\n'
} > "$PROMPT_FILE"
printf 'prompt size: %s bytes (~%s tokens)\n' "$(stat -c%s "$PROMPT_FILE")" "$(( $(stat -c%s "$PROMPT_FILE") / 4 ))"

log "concurrent: two requests at once, sampling VRAM every 0.5 s"
( while :; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
      sleep 0.5
  done ) > "$LOGDIR/vram.log" &
PVMON=$!

t0=$SECONDS
kachelctl ask - < "$PROMPT_FILE" > "$LOGDIR/req1.log" 2>&1 & P1=$!
# unique first line: request 2 would otherwise be a full prompt-cache hit of request 1
{ printf 'note-%s: ignore this line\n' "$RANDOM"; cat "$PROMPT_FILE"; } | \
    kachelctl ask - > "$LOGDIR/req2.log" 2>&1 & P2=$!
RC=0
wait "$P1" || { RC=1; echo ">>> request 1 failed (server OOM?)"; }
wait "$P2" || { RC=1; echo ">>> request 2 failed (server OOM?)"; }
kill "$PVMON" 2>/dev/null || true

printf 'concurrent wall time: %s s\n' "$((SECONDS - t0))"
printf 'VRAM peak: %s MiB (desktop baseline before: %s MiB)\n' \
    "$(sort -n "$LOGDIR/vram.log" | tail -1)" "$(head -1 "$LOGDIR/vram.log")"
printf 'per-request speed (compare against the single-request bench above):\n'
grep -hiE 'tok/s|speed|error|failed' "$LOGDIR"/req*.log || true

log "stop server"
kachelctl stop || true
rm -f "$PROMPT_FILE"
printf 'logs kept in %s\n' "$LOGDIR"

log "quality: prompt suite (includes tools-parallel, tools-nothink)"
kachelctl quality "$MODEL" --prompts || echo ">>> quality failed: check the suite output above"

cat <<EOF

=== done — record it ===
- bench history: ~/.config/kachelctl/bench/$MODEL.jsonl (concurrent numbers are NOT in there; add them by hand)
- docs/tuning/qwen4.md: new dated section at the top, table like the qwen4-abliterated-ud one
- models.toml: replace the "not benched" comment on $MODEL with the measured numbers
  (adopted n-cpu-moe = highest that survived BOTH load and the concurrent test, plus context)
- docs/agents.md: add the model to the parallel-requests table if you keep it
EOF
