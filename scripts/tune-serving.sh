#!/usr/bin/env bash
# Serving-level experiments, all still plain kachelctl args (models.toml layer):
#   A. prompt cache:  cache-ram default (8192) vs 16384 MiB     [bench --scenario cache]
#   B. ubatch-size:   2048 vs 4096                              [speed sweep]
#   C. MoE cache:     n-cpu-moe x moe-cache-mib matrix           [speed sweep]
#      (moe-cache-cpu-share stays 0: with load-mode none the experts are pinned and
#       upload runs at link speed, upstream says the CPU share then often does not help)
# C reads: higher n-cpu-moe frees VRAM for the cache; a variant wins only if the cache
# hits pay for the experts that moved to RAM. moe-cache-mib=0 is the disabled control.
# Failures are data: OOM at load OR on the first request (lazy cuBLAS) = that variant is out.
#
# WARNING: stops the running server first (bench refuses while a llama holds VRAM).
# Run it from a plain terminal, not from inside the session it serves. ~20-30 min total.
#
# Usage:   scripts/tune-serving.sh [--yes]
#          MODEL=... NCMOE=28,30,31 MOECACHE=0,1024,2048 CACHE_RAM=16384 scripts/tune-serving.sh
set -euo pipefail

MODEL=${MODEL:-qwen4-abliterated-agent}
NCMOE=${NCMOE:-28,30,31}
MOECACHE=${MOECACHE:-0,1024,2048}
CACHE_RAM=${CACHE_RAM:-16384}
cd "$(dirname "$0")/.."

log() { printf '\n=== %s ===\n' "$*"; }
fail() { printf '\nFAILED: %s\n' "$*" >&2; exit 1; }

if [[ "${1:-}" != "--yes" ]]; then
    printf 'This stops the running kachelctl server and runs ~15 bench variants (20-30 min).\n'
    printf 'Continue? [y/N] '
    read -r ans
    [[ "$ans" == [yY]* ]] || fail "aborted"
fi

log "check (validates moe-cache-mib etc. against the pinned build)"
kachelctl check

log "stop any running server"
kachelctl stop || true

log "A. prompt cache: scenario cache, default cache-ram vs ${CACHE_RAM}"
printf -- '--- default (8192) ---\n'
kachelctl bench "$MODEL" --scenario cache || echo ">>> baseline cache scenario failed"
printf -- '--- cache-ram=%s ---\n' "$CACHE_RAM"
kachelctl bench "$MODEL" --scenario cache --set "cache-ram=$CACHE_RAM" || \
    echo ">>> cache-ram=$CACHE_RAM scenario failed"
printf 'NOTE: the scenario switches a handful of ~13.6k-token conversations; it may not\n'
printf 'saturate a bigger cache (8 GiB already held 8 of them). A tie here does not mean\n'
printf 'the bigger cache is useless — agent sessions with more/longer conversations do not\n'
printf 'show up in this scenario. Judge on memory headroom (128 GB RAM) and no regression.\n'

log "B. ubatch sweep: 2048 vs 4096 (batch-size is 4096, so 4096 is the ceiling)"
kachelctl bench "$MODEL" --sweep ubatch-size=2048,4096 || \
    echo ">>> a ubatch variant failed (4096 needs bigger compute buffers; VRAM is tight)"

log "C. MoE cache matrix: n-cpu-moe=$NCMOE x moe-cache-mib=$MOECACHE"
kachelctl bench "$MODEL" --sweep "n-cpu-moe=$NCMOE" --sweep "moe-cache-mib=$MOECACHE" || \
    echo ">>> matrix ended early: treat failed cells as out (OOM at load or first request)"

cat <<EOF

=== done — judge and record ===
- A: adopt cache-ram=$CACHE_RAM in models.toml [defaults.args] only if no regression
  (it is RAM-side; the win is eviction headroom the scenario may not show)
- B: ubatch 4096 only if prompt speed gains >3% and nothing OOMs under load
- C: for each n-cpu-moe, compare moe-cache-mib 0 vs 1024/2048 on tg AND pp_long.
  Winners: highest tok/s within noise; record the VRAM column too — the cache eats
  exactly the headroom the fit_target_mib reserves, so re-run the concurrent test
  (scripts/tune-agent.sh step 3) before adopting anything with a nonzero cache.
- Then: bench history in bench/$MODEL.jsonl, new section in docs/tuning/qwen4.md,
  the args in models.toml, commit.
EOF
