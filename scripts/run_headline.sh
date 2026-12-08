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
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-data/results/headline}
mkdir -p "$OUT"
REF=data/reference
NSS=$REF/dr4_candidates_nss_full.csv
EPOCH=data/epoch/candidates,data/epoch/candidates_faint
FLAGS=data/epoch/nss_flags

cargo build --release -q
BIN=target/release/gaia-orbits
[ -x "$BIN" ] || BIN=target/release/gaia-orbits.exe
COMMON=(--nss-flags "$FLAGS" --nss "$NSS" --threads 8)

# 1. The reproduction gate: every DR4 orbit evaluated at its published
#    parameters on its own data (independent of rustellar).
python -I scripts/reproduce_nss.py \
  "$NSS,$REF/dr4_candidates_nss_multiple_orbits.csv" "$EPOCH" "$FLAGS" "$OUT/reproduce.csv" \
  --rv-from "$NSS,$REF/dr4_multiple_orbits_rv.csv" > "$OUT/reproduce.log"

# 2. Which objective each pipeline's solutions are stationary points of
#    (errors alone, or with the published jitter in quadrature).
python -I scripts/stationarity.py "$NSS" "$EPOCH" "$FLAGS" "$OUT/stationarity.csv" \
  --types Orbital,OrbitalPoorlyConstrained,OrbitalAlternative > "$OUT/stationarity.log"

# 3. Per solution type: DR4's likelihood and a local ascent from each DR4
#    orbit, then our blind global search, on the same data. The exoplanet
#    pipeline's likelihood fits the jitter by maximum likelihood (Sahlmann et
#    al. 2026); the binary pipeline's objective is chi^2 with its own errors
#    (TUWE where rescaled, its published jitter in quadrature, held fixed).
for kind in OrbitalAlternative Orbital OrbitalPoorlyConstrained; do
  case $kind in
    OrbitalAlternative) short=oa; MODE=() ;;
    Orbital) short=orb; MODE=(--no-jitter --dr4-errors) ;;
    OrbitalPoorlyConstrained) short=opc; MODE=(--no-jitter --dr4-errors) ;;
  esac
  python -I - "$NSS" "$kind" "$OUT/${short}_ids.csv" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
d[d.solution_type == sys.argv[2]].source_id.drop_duplicates().to_frame().to_csv(sys.argv[3], index=False)
EOF
  for part in bright:data/epoch/candidates faint:data/epoch/candidates_faint; do
    name=${part%%:*}; dir=${part#*:}
    "$BIN" at-solutions "$NSS" "$dir" "$OUT/${short}_ascent_$name.csv" "${COMMON[@]}" --nss-type "$kind" ${MODE[@]+"${MODE[@]}"} \
      2> "$OUT/${short}_ascent_$name.log"
    "$BIN" orbit "$OUT/${short}_ids.csv" "$dir" "$OUT/${short}_$name.csv" "${COMMON[@]}" --nss-type "$kind" ${MODE[@]+"${MODE[@]}"} \
      > "$OUT/${short}_$name.log" 2>&1
  done
  # 4. The comparison, and 5. every likelihood behind it recomputed
  #    independently (numpy).
  VERIFY=(); [ "$kind" = OrbitalAlternative ] || VERIFY=(--dr4-errors)
  python -I scripts/compare_headline.py "$NSS" "$OUT/${short}_bright.csv,$OUT/${short}_faint.csv" \
    "$OUT/${short}_ascent_bright.csv,$OUT/${short}_ascent_faint.csv" "$OUT/compare_$short" --type "$kind" > /dev/null
  python -I scripts/verify_lnl.py "$NSS" "$OUT/${short}_bright.csv,$OUT/${short}_faint.csv" \
    "$OUT/${short}_ascent_bright.csv,$OUT/${short}_ascent_faint.csv" "$EPOCH" "$FLAGS" "$OUT/verify_$short.csv" \
    --type "$kind" ${VERIFY[@]+"${VERIFY[@]}"} > "$OUT/verify_$short.log"
done

# 6. Injection and recovery: 300 DR4 OrbitalAlternative orbits, two noise
#    draws each, simulated on their own transits and searched blind.
"$BIN" inject "$NSS" data/epoch/candidates "$OUT/inject.csv" "${COMMON[@]}" --nss-type OrbitalAlternative \
  --seeds 2 --limit 300 2> "$OUT/inject.log"
python -I scripts/analyse_inject.py "$OUT/inject.csv" "$OUT/inject_summary" > /dev/null

# 7. Companion masses from DR4's orbits and ours, with DR4's host masses.
python -I scripts/companion_masses.py "$NSS" "$REF/dr4_candidates_nss_masses.csv" "$OUT/masses" \
  "OrbitalAlternative=$OUT/oa_bright.csv,$OUT/oa_faint.csv=$OUT/compare_oa_sources.csv" \
  "Orbital=$OUT/orb_bright.csv,$OUT/orb_faint.csv=$OUT/compare_orb_sources.csv" \
  "OrbitalPoorlyConstrained=$OUT/opc_bright.csv,$OUT/opc_faint.csv=$OUT/compare_opc_sources.csv" > /dev/null

# 8. The manifest: code versions, inputs' checksums, outputs' checksums.
{
  echo "date: $(date -u +%FT%TZ)"
  echo "gaia-orbits: $(git rev-parse HEAD)$(git diff --quiet || echo ' (uncommitted changes)')"
  echo "rustellar: $(git -C ../rustellar rev-parse HEAD)"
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
