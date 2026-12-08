#!/usr/bin/env bash
# Regenerate every number of the DR4 comparison from the downloaded inputs,
# and record what produced them.
#
# Inputs (fetched once; their SHA-256 are written to the manifest):
#   data/reference/dr4_candidates_nss_full.csv   scripts/nss_orbits.py --candidates
#   data/reference/dr4_candidates_nss_supp.csv   ... --table nss_two_body_orbit_supp
#   data/reference/dr4_candidates_nss_multiple_orbits{,_supp}.csv  ... --table nss_multiple_orbits{,_supp}
#   data/reference/dr4_candidates_nss_masses.csv scripts/fetch_masses.py
#   data/epoch/candidates/, data/epoch/candidates_faint/   scripts/fetch_epoch_astrometry.py
#   data/epoch/nss_flags/                         scripts/fetch_nss_flags_bulk.py (ESA bulk NssEpochFlags)
#   data/reference/dr4_multiple_orbits_rv.csv     gaiadr4.gaia_source radial_velocity of the
#     nss_multiple_orbits sources without one in nss_two_body_orbit (that table gives none)
#
# Usage: bash scripts/run_headline.sh [OUT_DIR]   (default data/results/headline)
#
# Pausing: stop it at any point (Ctrl-C, closing the window, shutting the
# machine down) and run the same command again to carry on. Each step marks
# itself done in OUT_DIR/.done when it finishes and is skipped on a rerun;
# the long steps (orbit, at-solutions, inject) also resume within
# themselves from their last completed source, and give the same rows as an
# uninterrupted run. A step stopped part-way is redone from its start, or
# from its last source for those three. Sleep or hibernation pause it
# without any of this. To start again from scratch, remove OUT_DIR; after
# changing the code, use a new OUT_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-data/results/headline}
mkdir -p "$OUT/.done"
REF=data/reference
NSS=$REF/dr4_candidates_nss_full.csv
MULTI=$REF/dr4_candidates_nss_multiple_orbits.csv
RV_FROM="$NSS,$REF/dr4_multiple_orbits_rv.csv"
EPOCH=data/epoch/candidates,data/epoch/candidates_faint
FLAGS=data/epoch/nss_flags

cargo build --release -q
BIN=target/release/gaia-orbits
[ -x "$BIN" ] || BIN=target/release/gaia-orbits.exe

# step NAME COMMAND...: run COMMAND unless NAME is marked done, then mark it.
step() {
  local name=$1; shift
  if [ -e "$OUT/.done/$name" ]; then echo "skip $name (done)"; return; fi
  echo "$(date -u +%FT%TZ) $name"
  "$@"
  touch "$OUT/.done/$name"
}

# 1. The reproduction gate: every DR4 orbit evaluated at its published
#    parameters on its own data (independent of rustellar).
reproduce() {
  python -I scripts/reproduce_nss.py "$NSS,$MULTI" "$EPOCH" "$FLAGS" "$OUT/reproduce.csv" \
    --rv-from "$RV_FROM" > "$OUT/reproduce.log"
}
step reproduce reproduce

# 2. Which objective each pipeline's solutions are stationary points of
#    (errors alone, or with the published jitter in quadrature).
stationarity() {
  python -I scripts/stationarity.py "$NSS" "$EPOCH" "$FLAGS" "$OUT/stationarity.csv" \
    --types Orbital,OrbitalPoorlyConstrained,OrbitalAlternative > "$OUT/stationarity.log"
}
step stationarity stationarity

# 3. Per solution type: DR4's likelihood and a local ascent from each DR4
#    solution, then our blind global search, on the same data and model. The
#    exoplanet pipeline's likelihood fits the jitter by maximum likelihood
#    (Sahlmann et al. 2026); its OrbitalAlternativeAcceleration, Jerk and
#    Multiple solutions (nss_multiple_orbits, radial velocities from
#    --rv-from) are fitted with an acceleration or a jerk under the orbit, or
#    two orbits. The binary pipeline's objective is chi^2 with its own errors
#    (TUWE where rescaled, its published jitter in quadrature, held fixed).
ids() {
  python -I - "$1" "$2" "$3" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
d[d.solution_type == sys.argv[2]].source_id.drop_duplicates().to_frame().to_csv(sys.argv[3], index=False)
EOF
}
refit() {  # refit KIND SHORT TABLE NAME DIR MODE...
  local kind=$1 short=$2 table=$3 name=$4 dir=$5; shift 5
  local common=(--nss-flags "$FLAGS" --nss "$table" --nss-type "$kind" --threads 8 --rv-from "$RV_FROM")
  "$BIN" at-solutions "$table" "$dir" "$OUT/${short}_ascent_$name.csv" "${common[@]}" "$@" \
    2>> "$OUT/${short}_ascent_$name.log"
  "$BIN" orbit "$OUT/${short}_ids.csv" "$dir" "$OUT/${short}_$name.csv" "${common[@]}" "$@" \
    >> "$OUT/${short}_$name.log" 2>&1
}
compare() {  # compare KIND SHORT TABLE VERIFY...
  local kind=$1 short=$2 table=$3; shift 3
  python -I scripts/compare_headline.py "$table" "$OUT/${short}_bright.csv,$OUT/${short}_faint.csv" \
    "$OUT/${short}_ascent_bright.csv,$OUT/${short}_ascent_faint.csv" "$OUT/compare_$short" --type "$kind" > /dev/null
  python -I scripts/verify_lnl.py "$table" "$OUT/${short}_bright.csv,$OUT/${short}_faint.csv" \
    "$OUT/${short}_ascent_bright.csv,$OUT/${short}_ascent_faint.csv" "$EPOCH" "$FLAGS" "$OUT/verify_$short.csv" \
    --type "$kind" --rv-from "$RV_FROM" "$@" > "$OUT/verify_$short.log"
}
for kind in OrbitalAlternative Orbital OrbitalPoorlyConstrained \
    OrbitalAlternativeAcceleration OrbitalAlternativeJerk OrbitalAlternativeMultiple; do
  TABLE=$NSS; MODE=(); VERIFY=()
  case $kind in
    OrbitalAlternative) short=oa ;;
    Orbital) short=orb; MODE=(--no-jitter --dr4-errors); VERIFY=(--dr4-errors) ;;
    OrbitalPoorlyConstrained) short=opc; MODE=(--no-jitter --dr4-errors); VERIFY=(--dr4-errors) ;;
    OrbitalAlternativeAcceleration) short=acc; TABLE=$MULTI ;;
    OrbitalAlternativeJerk) short=jrk; TABLE=$MULTI ;;
    OrbitalAlternativeMultiple) short=mul; TABLE=$MULTI ;;
  esac
  step "${short}_ids" ids "$TABLE" "$kind" "$OUT/${short}_ids.csv"
  for part in bright:data/epoch/candidates faint:data/epoch/candidates_faint; do
    name=${part%%:*}; dir=${part#*:}
    step "${short}_$name" refit "$kind" "$short" "$TABLE" "$name" "$dir" ${MODE[@]+"${MODE[@]}"}
  done
  # 4. The comparison, and 5. every likelihood behind it recomputed
  #    independently (numpy).
  step "compare_$short" compare "$kind" "$short" "$TABLE" ${VERIFY[@]+"${VERIFY[@]}"}
done

# 6. Injection and recovery: every DR4 solution refitted above (the binary
#    pipeline's with 12 parameters), two noise draws each, simulated on its
#    own transits from its published orbits and searched blind with the same
#    model; and one null draw each (the orbits left out) for the
#    false-positive rate. Each draw's noise comes from its source and seed.
inject() {  # inject KIND SHORT TABLE MODE...
  local kind=$1 short=$2 table=$3; shift 3
  local common=(--nss-flags "$FLAGS" --nss "$table" --nss-type "$kind" --threads 8 --rv-from "$RV_FROM")
  for dir in data/epoch/candidates data/epoch/candidates_faint; do
    "$BIN" inject "$table" "$dir" "$OUT/inject_$short.csv" "${common[@]}" --seeds 2 "$@" 2>> "$OUT/inject_$short.log"
    "$BIN" inject "$table" "$dir" "$OUT/inject_${short}_null.csv" "${common[@]}" --seeds 1 --null "$@"       2>> "$OUT/inject_${short}_null.log"
  done
}
for kind in OrbitalAlternative Orbital OrbitalPoorlyConstrained     OrbitalAlternativeAcceleration OrbitalAlternativeJerk OrbitalAlternativeMultiple; do
  TABLE=$NSS; MODE=()
  case $kind in
    OrbitalAlternative) short=oa ;;
    Orbital) short=orb; MODE=(--no-jitter --dr4-errors) ;;
    OrbitalPoorlyConstrained) short=opc; MODE=(--no-jitter --dr4-errors) ;;
    OrbitalAlternativeAcceleration) short=acc; TABLE=$MULTI ;;
    OrbitalAlternativeJerk) short=jrk; TABLE=$MULTI ;;
    OrbitalAlternativeMultiple) short=mul; TABLE=$MULTI ;;
  esac
  step "inject_$short" inject "$kind" "$short" "$TABLE" ${MODE[@]+"${MODE[@]}"}
done
summarise_injections() {
  local files=()
  for short in oa orb opc acc jrk mul; do files+=("$OUT/inject_$short.csv" "$OUT/inject_${short}_null.csv"); done
  python -I scripts/analyse_inject.py "${files[@]}" "$OUT/inject_summary" > /dev/null
}
step inject_summary summarise_injections

# 7. Companion masses from DR4's orbits and ours, with DR4's host masses.
masses() {
  python -I scripts/companion_masses.py "$NSS" "$REF/dr4_candidates_nss_masses.csv" "$OUT/masses" \
    "OrbitalAlternative=$OUT/oa_bright.csv,$OUT/oa_faint.csv=$OUT/compare_oa_sources.csv" \
    "Orbital=$OUT/orb_bright.csv,$OUT/orb_faint.csv=$OUT/compare_orb_sources.csv" \
    "OrbitalPoorlyConstrained=$OUT/opc_bright.csv,$OUT/opc_faint.csv=$OUT/compare_opc_sources.csv" > /dev/null
}
step masses masses

# 8. Checks of the search's starts on these outputs (scripts/search_checks.sh).
step search_checks bash scripts/search_checks.sh "$OUT"

# 9. The manifest: code versions, inputs' checksums, outputs' checksums.
{
  echo "date: $(date -u +%FT%TZ)"
  echo "gaia-orbits: $(git rev-parse HEAD)$(git diff --quiet || echo ' (uncommitted changes)')"
  echo "rustellar: $(grep -m1 -o 'git+https://github.com/khaelemw/rustellar[^"]*' Cargo.lock || echo 'path dependency')"
  echo "python: $(python -I -c 'import sys, numpy, pandas, scipy; print(sys.version.split()[0], "numpy", numpy.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__)')"
  echo "inputs:"
  sha256sum "$NSS" "$REF"/dr4_candidates_nss_supp.csv "$REF"/dr4_candidates_nss_multiple_orbits*.csv \
    "$REF"/dr4_multiple_orbits_rv.csv "$REF"/dr4_candidates_nss_masses.csv
  echo "  epoch files: $(ls data/epoch/candidates data/epoch/candidates_faint | wc -l); flags files: $(ls "$FLAGS" | wc -l)"
  echo "  epoch+flags tree digest: $(cat data/epoch/candidates/*.csv data/epoch/candidates_faint/*.csv "$FLAGS"/*.csv | sha256sum | cut -d' ' -f1)"
  echo "outputs:"
  sha256sum "$OUT"/*.csv "$OUT"/*.json
} > "$OUT/MANIFEST.txt"
echo "done: $OUT/MANIFEST.txt"
