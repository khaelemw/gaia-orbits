"""Summarise scripts/search_checks.sh: is the search's default number of
highest-trial starts converged, and what do those starts change, on DR4's
solutions and on simulations with known orbits?

usage: python -I scripts/analyse_search_checks.py OUT_DIR

Reads OUT_DIR (scripts/run_headline.sh, the default search) and
OUT_DIR/checks (the same refits and injections with other starts); writes
OUT_DIR/checks/search_checks.{md,json}.

- Convergence: for each model's sample, the sources whose ln L with 20 or 40
  highest-trial starts exceeds the default's by more than TOL; none means
  more starts find no higher maximum.
- Peaks only against DR4: the outcomes of scripts/compare_headline.py
  (same, higher or missed against DR4's maximum) with --trial-starts 0
  beside the default's.
- Peaks only on the simulations: draws matched on (source_id, seed), with
  the same simulated data where ln L at the true orbit agrees to 1e-9; the
  searches that end more than TOL below it, with each search, by the true
  period over the data's time span.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

TOL = 0.01
SHORTS = {"oa": "OrbitalAlternative", "orb": "Orbital", "opc": "OrbitalPoorlyConstrained",
          "acc": "OrbitalAlternativeAcceleration", "jrk": "OrbitalAlternativeJerk",
          "mul": "OrbitalAlternativeMultiple"}
PERIOD_OVER_BASELINE = [0, 0.5, 1, 2, np.inf]


def fits(paths):
    found = [p for p in paths if os.path.exists(p)]
    if not found:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(p, dtype={"source_id": str}) for p in found]).drop_duplicates("source_id") \
        .set_index("source_id")


def convergence(out, chk, short):
    base = fits([f"{out}/{short}_bright.csv", f"{out}/{short}_faint.csv"])
    rows = {}
    for n in (20, 40):
        more = fits(glob.glob(f"{chk}/conv_{short}_t{n}_*.csv"))
        if more.empty:
            continue
        g = (more.ln_l_keplerian - base.ln_l_keplerian.reindex(more.index)).dropna()
        rows[n] = {"sources": int(len(g)), "higher_by_over_tol": int((g > TOL).sum()),
                   "lower_by_over_tol": int((g < -TOL).sum()), "max_gain": float(g.max()),
                   "median_seconds": float(more.seconds.median())}
    sample = fits(glob.glob(f"{chk}/conv_{short}_t20_*.csv")).index
    default_seconds = float(base.seconds.reindex(sample).median()) if len(sample) else float("nan")
    return {"default_median_seconds": default_seconds, "by_starts": rows}


def outcomes(path):
    if not os.path.exists(path):
        return None
    j = json.load(open(path))
    return {"refit": j["counts"]["refit"], **j["outcomes"]}


def injections(out, chk, short):
    path = f"{chk}/inject_{short}_t0.csv"
    if not (os.path.exists(path) and os.path.exists(f"{out}/inject_{short}.csv")):
        return None
    peaks = pd.read_csv(path, dtype={"source_id": str})
    default = pd.read_csv(f"{out}/inject_{short}.csv", dtype={"source_id": str})
    default = default[default.null == 0]
    m = peaks.merge(default, on=["source_id", "seed"], suffixes=("_peaks", "_default"))
    same = (m.ln_l_truth_peaks - m.ln_l_truth_default).abs() < 1e-9
    m = m[same]
    below_peaks = m.ln_l_keplerian_peaks < m.ln_l_truth_peaks - TOL
    below_default = m.ln_l_keplerian_default < m.ln_l_truth_default - TOL
    ratio = m.period_true_default / m.baseline_days_default
    strata = []
    for lo, hi in zip(PERIOD_OVER_BASELINE[:-1], PERIOD_OVER_BASELINE[1:]):
        k = (ratio >= lo) & (ratio < hi)
        strata.append({"range": [lo, None if np.isinf(hi) else hi], "draws": int(k.sum()),
                       "below_truth_peaks_only": int((below_peaks & k).sum()),
                       "below_truth_default": int((below_default & k).sum())})
    return {"draws_matched": int(len(same)), "same_simulation": int(same.sum()),
            "below_truth_peaks_only": int(below_peaks.sum()), "below_truth_default": int(below_default.sum()),
            "default_not_below_where_peaks_below": int((below_peaks & ~below_default).sum()),
            "by_period_over_baseline": strata}


def main():
    out = sys.argv[1]
    chk = os.path.join(out, "checks")
    result = {"tolerance_ln_l": TOL, "models": {}}
    lines = ["# Checks of the search's starts", "",
             f"Tolerance {TOL} in ln L. Default: the run in {out}; peaks only: --trial-starts 0.", ""]
    conv_lines = ["## Convergence: more highest-trial starts", "",
                  "| model | sources | higher with 20 | higher with 40 | max gain (40) | median s: default, 20, 40 |",
                  "|---|---|---|---|---|---|"]
    dr4_lines = ["## Against DR4's maxima: peaks only and default", "",
                 "| model | refit | same (peaks only, default) | higher | missed |", "|---|---|---|---|---|"]
    inj_lines = ["## Simulations: searches ending below the true orbit's ln L", ""]
    for short, kind in SHORTS.items():
        c = convergence(out, chk, short)
        p, d = outcomes(f"{chk}/compare_{short}_t0.json"), outcomes(f"{out}/compare_{short}.json")
        inj = injections(out, chk, short)
        result["models"][kind] = {"convergence": c, "dr4_peaks_only": p, "dr4_default": d, "injections": inj}
        b = c["by_starts"]
        if b:
            t20, t40 = b.get(20, {}), b.get(40, {})
            conv_lines.append(
                f"| {kind} | {t20.get('sources', '')} | {t20.get('higher_by_over_tol', '')} | "
                f"{t40.get('higher_by_over_tol', '')} | {t40.get('max_gain', float('nan')):.4f} | "
                f"{c['default_median_seconds']:.2f}, {t20.get('median_seconds', float('nan')):.2f}, "
                f"{t40.get('median_seconds', float('nan')):.2f} |")
        if p and d:
            dr4_lines.append(f"| {kind} | {d['refit']} | {p['same']}, {d['same']} | {p['higher']}, {d['higher']} | "
                             f"{p['missed']}, {d['missed']} |")
        if inj:
            inj_lines += [f"### {kind}", "",
                          f"- draws matched {inj['draws_matched']}, same simulated data {inj['same_simulation']}",
                          f"- below the truth: peaks only {inj['below_truth_peaks_only']}, "
                          f"default {inj['below_truth_default']}", "",
                          "| P / time span | draws | peaks only | default |", "|---|---|---|---|"]
            for s in inj["by_period_over_baseline"]:
                hi = "inf" if s["range"][1] is None else s["range"][1]
                inj_lines.append(f"| {s['range'][0]} to {hi} | {s['draws']} | {s['below_truth_peaks_only']} | "
                                 f"{s['below_truth_default']} |")
            inj_lines.append("")
    lines += conv_lines + [""] + dr4_lines + [""] + inj_lines
    with open(os.path.join(chk, "search_checks.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(chk, "search_checks.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
