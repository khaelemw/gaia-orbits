"""Injection-recovery summary: coverage of the quoted errors, bias, search
failures, the e -> 1 boundary rate, recovery by signal and by period, and the
false-alarm calibration on null simulations.

usage: python -I scripts/analyse_inject.py INJECT.csv [INJECT.csv ...] OUT_PREFIX

Each input is the output of `gaia-orbits inject`: DR4's published orbits
simulated on the real epoch sampling and errors, then searched blind with
the same model; rows with `null` = 1 are the same astrometry with the orbits
left out (`--null`). `ln_l_truth` is the profile ln L at the true orbits;
the search's maximum should be at least that (`search_missed` otherwise).

Coverage is the fraction of draws with |fit - true| < error, where error is
half the central 68.27% Monte Carlo interval; a calibrated error gives 68.27%,
with a binomial standard error sqrt(p (1 - p) / n) quoted beside it. An
orbit counts as recovered when its period is within 5% of the truth's (for
two orbits, both, each taken in increasing period).

Recovery is reported by the solution's published `significance` (a0 over its
error; DR4's orbits need it above a threshold) and by the true period over
the data's time span. On the null simulations, the fraction whose circular
periodogram's false-alarm probability falls below alpha should be at most
alpha (Baluev 2008 is an upper bound); the fraction where BIC prefers the
Keplerian model over the single star, acceleration and jerk is reported too.
"""

import json
import sys

import numpy as np
import pandas as pd

TOL = 0.01
NOMINAL = 0.6827
PARAMS = ["period", "eccentricity", "semi_major_axis", "inclination", "parallax", "pmra", "pmdec"]
SIGNIFICANCE = [0, 5, 10, 20, np.inf]
PERIOD_OVER_BASELINE = [0, 0.5, 1, 2, np.inf]
ALPHAS = [0.001, 0.01, 0.05, 0.1, 0.5]


def binomial_se(p, n):
    return float(np.sqrt(p * (1 - p) / n)) if n else float("nan")


def recovered(d):
    """Period (both periods, for two orbits) within 5% of the truth's."""
    if "period2_true" in d and d.period2_true.notna().any():
        true = np.sort(d[["period_true", "period2_true"]].to_numpy(), axis=1)
        found = np.sort(d[["period", "period2"]].to_numpy(), axis=1)
        return pd.Series((np.abs(found / true - 1) < 0.05).all(axis=1), index=d.index)
    return (d.period / d.period_true - 1).abs() < 0.05


def strata(d, column, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = d[(d[column] >= lo) & (d[column] < hi)]
        n = int(len(g))
        rec = int(recovered(g).sum()) if n else 0
        out.append({"range": [lo, None if np.isinf(hi) else hi], "draws": n, "recovered": rec,
                    "recovered_fraction": rec / n if n else float("nan"),
                    "search_missed": int(((g.ln_l_keplerian - g.ln_l_truth) < -TOL).sum()),
                    "boundary_e": int((g.eccentricity > 0.99).sum())})
    return out


def summary(d, label):
    out = {"label": label, "draws": int(len(d)), "sources": int(d.source_id.nunique())}
    dl = d.ln_l_keplerian - d.ln_l_truth
    out["search_missed"] = int((dl < -TOL).sum())
    out["delta_ln_l_median"] = float(dl.median())
    out["boundary_e"] = int((d.eccentricity > 0.99).sum())
    rec = recovered(d)
    out["period_within_5pct"] = int(rec.sum())
    if "significance" in d:
        out["by_significance"] = strata(d, "significance", SIGNIFICANCE)
    if "baseline_days" in d:
        d = d.assign(period_over_baseline=d.period_true / d.baseline_days)
        out["by_period_over_baseline"] = strata(d, "period_over_baseline", PERIOD_OVER_BASELINE)
    good = d[rec]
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
            "binomial_se": binomial_se(NOMINAL, n),
            "median_pull": float(pull.median()) if n else float("nan"),
            "median_relative_bias": float((diff / t[ok].abs()).median()) if n and p != "inclination" else None,
        }
    return out


def null_summary(d, label):
    n = int(len(d))
    out = {"label": label, "draws": n, "sources": int(d.source_id.nunique()), "false_alarm": []}
    for a in ALPHAS:
        k = int((d.false_alarm_probability < a).sum())
        out["false_alarm"].append({"alpha": a, "below": k, "fraction": k / n if n else float("nan"),
                                   "binomial_se": binomial_se(a, n)})
    others = d[["bic_single", "bic_acceleration", "bic_jerk"]].min(axis=1)
    out["bic_prefers_keplerian"] = int((d.bic_keplerian < others).sum())
    out["search_missed"] = int(((d.ln_l_keplerian - d.ln_l_truth) < -TOL).sum())
    return out


def strata_lines(title, rows):
    lines = [f"| {title} | draws | recovered | fraction | search missed | e > 0.99 |", "|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = r["range"]
        rng = f"{lo} to {hi}" if hi is not None else f">= {lo}"
        frac = "" if r["draws"] == 0 else f"{r['recovered_fraction']:.3f}"
        lines.append(f"| {rng} | {r['draws']} | {r['recovered']} | {frac} | {r['search_missed']} | {r['boundary_e']} |")
    return lines + [""]


def main():
    *inputs, prefix = sys.argv[1:]
    results = []
    lines = ["# Injection-recovery", "", f"Nominal coverage {NOMINAL:.4f}; tolerance {TOL} in ln L.", ""]
    for path in inputs:
        d = pd.read_csv(path)
        null = d[d.null == 1] if "null" in d else d.iloc[0:0]
        d = d[d.null == 0] if "null" in d else d
        if len(d):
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
            ]
            if "by_significance" in s:
                lines += strata_lines("significance", s["by_significance"])
            if "by_period_over_baseline" in s:
                lines += strata_lines("P / time span", s["by_period_over_baseline"])
            lines += ["| parameter | n | within 1 error | binomial s.e. | median pull | median relative bias |",
                      "|---|---|---|---|---|---|"]
            for p, c in s["coverage"].items():
                bias = "" if c["median_relative_bias"] is None else f"{c['median_relative_bias']:.4f}"
                lines.append(
                    f"| {p} | {c['n']} | {c['within_1_error']:.3f} | {c['binomial_se']:.3f} | {c['median_pull']:.3f} | {bias} |"
                )
            lines.append("")
        if len(null):
            s = null_summary(null, path)
            results.append(s)
            lines += [f"## {path}: null simulations", "", f"- draws {s['draws']} on {s['sources']} sources",
                      f"- BIC prefers the Keplerian model: {s['bic_prefers_keplerian']}",
                      f"- search below the truth's ln L by more than {TOL}: {s['search_missed']}", "",
                      "| alpha | FAP < alpha | fraction | binomial s.e. at alpha |", "|---|---|---|---|"]
            for r in s["false_alarm"]:
                lines.append(f"| {r['alpha']} | {r['below']} | {r['fraction']:.4f} | {r['binomial_se']:.4f} |")
            lines.append("")
    with open(prefix + ".md", "w") as f:
        f.write("\n".join(lines))
    with open(prefix + ".json", "w") as f:
        json.dump(results, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
