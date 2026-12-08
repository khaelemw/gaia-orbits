"""Injection-recovery summary: coverage of the quoted errors, bias, search
failures and the e -> 1 boundary rate on simulated data.

usage: python -I scripts/analyse_inject.py INJECT.csv [INJECT.csv ...] OUT_PREFIX

Each input is the output of `gaia-orbits inject`: DR4's published
OrbitalAlternative orbits simulated on the real epoch sampling and errors,
then searched blind. `ln_l_truth` is the profile ln L at the true (P, e, tp);
the search's maximum should be at least that (`search_missed` otherwise).

Coverage is the fraction of draws with |fit - true| < error, where error is
half the central 68.27% Monte Carlo interval; a calibrated error gives 68.27%,
with a binomial standard error sqrt(p (1 - p) / n) quoted beside it.
"""

import json
import sys

import numpy as np
import pandas as pd

TOL = 0.01
NOMINAL = 0.6827
PARAMS = ["period", "eccentricity", "semi_major_axis", "inclination", "parallax", "pmra", "pmdec"]


def summary(d, label):
    out = {"label": label, "draws": int(len(d)), "sources": int(d.source_id.nunique())}
    dl = d.ln_l_keplerian - d.ln_l_truth
    out["search_missed"] = int((dl < -TOL).sum())
    out["delta_ln_l_median"] = float(dl.median())
    out["boundary_e"] = int((d.eccentricity > 0.99).sum())
    p_rel = (d.period / d.period_true - 1).abs()
    out["period_within_5pct"] = int((p_rel < 0.05).sum())
    good = d[p_rel < 0.05]
    out["coverage"] = {}
    for p in PARAMS:
        t, v, e = good[f"{p}_true"], good[p], good[f"{p}_error"]
        ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
        diff = (v - t)[ok]
        pull = diff / e[ok]
        n = int(ok.sum())
        frac = float((pull.abs() < 1).mean()) if n else float("nan")
        out["coverage"][p] = {
            "n": n,
            "within_1_error": frac,
            "binomial_se": float(np.sqrt(NOMINAL * (1 - NOMINAL) / n)) if n else float("nan"),
            "median_pull": float(pull.median()) if n else float("nan"),
            "median_relative_bias": float((diff / t[ok].abs()).median()) if n and p != "inclination" else None,
        }
    return out


def main():
    *inputs, prefix = sys.argv[1:]
    results = []
    lines = ["# Injection-recovery", "", f"Nominal coverage {NOMINAL:.4f}; tolerance {TOL} in ln L.", ""]
    for path in inputs:
        d = pd.read_csv(path)
        s = summary(d, path)
        results.append(s)
        lines += [
            f"## {path}",
            "",
            f"- draws {s['draws']} on {s['sources']} sources",
            f"- search below the truth's ln L by more than {TOL}: {s['search_missed']}",
            f"- median ln L(max) - ln L(truth): {s['delta_ln_l_median']:.3f}",
            f"- e > 0.99 maxima: {s['boundary_e']}",
            f"- period within 5% of the truth: {s['period_within_5pct']}",
            "",
            "| parameter | n | within 1 error | binomial s.e. | median pull | median relative bias |",
            "|---|---|---|---|---|---|",
        ]
        for p, c in s["coverage"].items():
            bias = "" if c["median_relative_bias"] is None else f"{c['median_relative_bias']:.4f}"
            lines.append(
                f"| {p} | {c['n']} | {c['within_1_error']:.3f} | {c['binomial_se']:.3f} | {c['median_pull']:.3f} | {bias} |"
            )
        lines.append("")
    with open(prefix + ".md", "w") as f:
        f.write("\n".join(lines))
    with open(prefix + ".json", "w") as f:
        json.dump(results, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
