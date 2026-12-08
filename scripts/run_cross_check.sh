#!/usr/bin/env bash
# The kepmodel cross-check on the outputs of scripts/run_headline.sh: every
# OrbitalAlternative solution where our maximum is higher (inside the
# searched range) or missed, and 200 where it is the same, refitted by
# kepmodel's own optimiser from DR4's solution and from ours.
#
# Usage: bash scripts/run_cross_check.sh [OUT_DIR]   (default data/results/headline)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-data/results/headline}
KEPPY=data/competitors/venv-kepmodel/Scripts/python.exe
[ -x "$KEPPY" ] || KEPPY=data/competitors/venv-kepmodel/bin/python

python -I scripts/export_transits.py data/reference/dr4_candidates_nss_full.csv "$OUT/compare_oa_sources.csv" \
  "$OUT/oa_bright.csv,$OUT/oa_faint.csv" data/epoch/candidates,data/epoch/candidates_faint data/epoch/nss_flags \
  "$OUT/kepmodel_transits.npz" --same 200 --seed 1
"$KEPPY" -I scripts/cross_check_kepmodel.py "$OUT/kepmodel_transits.npz" "$OUT/kepmodel.csv" > "$OUT/kepmodel.log" 2>&1
{
  echo "date: $(date -u +%FT%TZ)"
  echo "gaia-orbits: $(git rev-parse HEAD)$(git diff --quiet || echo ' (uncommitted changes)')"
  echo "kepmodel: $("$KEPPY" -I -c 'import importlib.metadata as m; print(m.version("kepmodel"), "kepderiv", m.version("kepderiv"), "spleaf", m.version("spleaf"), "scipy", m.version("scipy"))')"
  sha256sum "$OUT/compare_oa_sources.csv" "$OUT/kepmodel_transits.npz" "$OUT/kepmodel.csv"
} > "$OUT/MANIFEST_kepmodel.txt"
cat "$OUT/kepmodel.md"
