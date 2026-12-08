#!/usr/bin/env bash
# Checks of the orbit search's starts on the outputs of scripts/run_headline.sh,
# on the same data and simulation seeds, with nothing else changed:
#
# 1. Convergence: the refits of a seeded random sample of each model's
#    sources with 20 and 40 highest-trial starts, against the run's default
#    (Search::default's trial_starts). A setting is converged when more
#    starts find no higher maximum.
# 2. Peaks only (--trial-starts 0, the search without the highest-trial
#    starts): every DR4 solution refitted and compared with DR4 as the run
#    does, so the starts' effect on that comparison is recalculable.
# 3. Peaks only on the simulations: the binary models' injections with the
#    same seeds (so the same simulated data), counting the searches that end
#    below the true orbit's ln L, against the run's default search.
#
# scripts/analyse_search_checks.py summarises them in OUT_DIR/checks/
# search_checks.{md,json}.
#
# Usage: bash scripts/search_checks.sh OUT_DIR   (after run_headline.sh OUT_DIR)
#        LIMIT=N bash scripts/search_checks.sh OUT_DIR   (a trial: the
#        injections stop after N sources a directory)
#
# Pausing: as run_headline.sh. Each step marks itself done in
# OUT_DIR/checks/.done; the refits and injections resume from their last
# completed source.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: bash scripts/search_checks.sh OUT_DIR}
CHK=$OUT/checks
mkdir -p "$CHK/.done"
REF=data/reference
NSS=$REF/dr4_candidates_nss_full.csv
MULTI=$REF/dr4_candidates_nss_multiple_orbits.csv
RV_FROM="$NSS,$REF/dr4_multiple_orbits_rv.csv"
FLAGS=data/epoch/nss_flags

cargo build --release -q
BIN=target/release/gaia-orbits
[ -x "$BIN" ] || BIN=target/release/gaia-orbits.exe

step() {
  local name=$1; shift
  if [ -e "$CHK/.done/$name" ]; then echo "skip checks/$name (done)"; return; fi
  echo "$(date -u +%FT%TZ) checks/$name"
  "$@"
  touch "$CHK/.done/$name"
}

# Each model: its short name, table, convergence sample size (0: every
# source) and the options the run gives it.
MODELS=(
  "OrbitalAlternative oa $NSS 200"
  "Orbital orb $NSS 200 --no-jitter --dr4-errors"
  "OrbitalPoorlyConstrained opc $NSS 200 --no-jitter --dr4-errors"
  "OrbitalAlternativeAcceleration acc $MULTI 100"
  "OrbitalAlternativeJerk jrk $MULTI 50"
  "OrbitalAlternativeMultiple mul $MULTI 0"
)

sample() {  # sample SHORT SIZE
  python -I - "$OUT/$1_ids.csv" "$CHK/conv_$1_ids.csv" "$2" <<'EOF'
import sys
import pandas as pd
ids = pd.read_csv(sys.argv[1], dtype={"source_id": str})
n = int(sys.argv[3])
(ids if n == 0 or n >= len(ids) else ids.sample(n, random_state=1)).to_csv(sys.argv[2], index=False)
EOF
}

refit() {  # refit KIND TABLE IDS OUT_PREFIX OPTIONS...
  local kind=$1 table=$2 ids=$3 prefix=$4; shift 4
  for part in bright:candidates faint:candidates_faint; do
    "$BIN" orbit "$ids" "data/epoch/${part#*:}" "${prefix}_${part%%:*}.csv" --nss-flags "$FLAGS" --nss "$table" \
      --nss-type "$kind" --threads 8 --rv-from "$RV_FROM" "$@" >> "${prefix}.log" 2>&1
  done
}

inject_peaks() {  # inject_peaks KIND SHORT TABLE OPTIONS...
  local kind=$1 short=$2 table=$3; shift 3
  for dir in data/epoch/candidates data/epoch/candidates_faint; do
    "$BIN" inject "$table" "$dir" "$CHK/inject_${short}_t0.csv" --nss-flags "$FLAGS" --nss "$table" \
      --nss-type "$kind" --threads 8 --rv-from "$RV_FROM" --seeds 2 --trial-starts 0 ${LIMIT:+--limit "$LIMIT"} "$@" \
      2>> "$CHK/inject_${short}_t0.log"
  done
}

compare_peaks() {  # compare_peaks KIND SHORT TABLE
  python -I scripts/compare_headline.py "$3" "$CHK/$2_t0_bright.csv,$CHK/$2_t0_faint.csv" \
    "$OUT/$2_ascent_bright.csv,$OUT/$2_ascent_faint.csv" "$CHK/compare_$2_t0" --type "$1" > /dev/null
}

for model in "${MODELS[@]}"; do
  read -r kind short table size mode <<< "$model"
  options=($mode)
  step "sample_$short" sample "$short" "$size"
  for n in 20 40; do
    step "conv_${short}_t$n" refit "$kind" "$table" "$CHK/conv_${short}_ids.csv" "$CHK/conv_${short}_t$n" \
      ${options[@]+"${options[@]}"} --trial-starts "$n"
  done
  step "${short}_t0" refit "$kind" "$table" "$OUT/${short}_ids.csv" "$CHK/${short}_t0" \
    ${options[@]+"${options[@]}"} --trial-starts 0
  step "compare_${short}_t0" compare_peaks "$kind" "$short" "$table"
done
step inject_orb_t0 inject_peaks Orbital orb "$NSS" --no-jitter --dr4-errors
step inject_opc_t0 inject_peaks OrbitalPoorlyConstrained opc "$NSS" --no-jitter --dr4-errors

python -I scripts/analyse_search_checks.py "$OUT"
{
  echo "date: $(date -u +%FT%TZ)"
  echo "gaia-orbits: $(git rev-parse HEAD)$(git diff --quiet || echo ' (uncommitted changes)')"
  echo "rustellar: $(grep -m1 -o 'git+https://github.com/khaelemw/rustellar[^"]*' Cargo.lock || echo 'path dependency')"
  sha256sum "$CHK"/*.csv "$CHK"/*.json
} > "$CHK/MANIFEST.txt"
echo "done: $CHK/search_checks.md"
