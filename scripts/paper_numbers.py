"""Every number quoted in the research note, read from one run's outputs.

usage: python -I scripts/paper_numbers.py OUT_DIR

Reads the outputs of scripts/run_headline.sh (and, where present,
scripts/run_cross_check.sh and scripts/search_checks.sh) in OUT_DIR and
writes OUT_DIR/paper_numbers.{md,json}: counts, extremes and percentiles
only, each beside the file it comes from. Nothing is refitted here.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

TYPES = {"oa": "OrbitalAlternative", "acc": "OrbitalAlternativeAcceleration", "jrk": "OrbitalAlternativeJerk",
         "mul": "OrbitalAlternativeMultiple", "orb": "Orbital", "opc": "OrbitalPoorlyConstrained"}
BINARY = ("Orbital", "OrbitalPoorlyConstrained")
BIC_LIMITS = (0.01, 0.1, 1.0)


def reproduce(out):
    d = pd.read_csv(f"{out}/reproduce.csv", dtype={"source_id": str})
    d = d[d.status == "ok"]
    dbic = (d.bic_repro - d.bic).abs()
    res = {"source": "reproduce.csv", "solutions": int(len(d)), "by_type": {}}
    for kind, g in d.groupby("solution_type"):
        x = dbic[g.index]
        res["by_type"][kind] = {"solutions": int(len(g)), "median": float(x.median()),
                                "q99": float(x.quantile(0.99)), "max": float(x.max())}
    for lim in BIC_LIMITS:
        bad = d[dbic > lim]
        res[f"above_{lim}"] = {"count": int(len(bad)),
                               "solutions": [f"{r.source_id} {r.solution_type} {abs(r.bic_repro - r.bic):.3g}"
                                             for r in bad.itertuples()]}
    return res


def stationarity(out):
    text = open(f"{out}/stationarity.log").read()
    res = {"source": "stationarity.log", "by_type": {}}
    for block in re.split(r"\n(?=\S)", text):
        head = re.match(r"(binary|exoplanet) (\S+): (\d+) solutions \((\d+) with jitter > 0\)", block)
        if not head:
            continue
        kind = head.group(2)
        r = {"solutions": int(head.group(3)), "with_jitter": int(head.group(4))}
        m = re.search(r"z_with_jitter \(jitter > 0\): median (\S+), 90% (\S+), 99% (\S+)", block)
        if m:
            r["gauss_newton_step_with_jitter_q99"] = float(m.group(3))
        m = re.search(r"z_errors_only \(jitter > 0\): median (\S+), 90% (\S+), 99% (\S+)", block)
        if m:
            r["gauss_newton_step_errors_only_median_q99"] = [float(m.group(1)), float(m.group(3))]
        m = re.search(r"\|ML jitter at published - published\| median (\S+), 99% (\S+) mas", block)
        if m:
            r["ml_jitter_difference_median_q99_mas"] = [float(m.group(1)), float(m.group(2))]
        m = re.search(r"< 0.002 for (\d+) of (\d+) .*?median (\S+), max (\S+)", block)
        if m:
            r["wilson_hilferty_within_0.002"] = [int(m.group(1)), int(m.group(2))]
            r["wilson_hilferty_max"] = float(m.group(4))
        res["by_type"][kind] = r
    b = [res["by_type"][k]["wilson_hilferty_within_0.002"] for k in BINARY if k in res["by_type"]]
    if b:
        res["binary_wilson_hilferty_within_0.002"] = [sum(x[0] for x in b), sum(x[1] for x in b)]
    return res


def compare(out):
    res = {"source": "compare_*.json, compare_*_sources.csv", "by_type": {}}
    for short, kind in TYPES.items():
        path = f"{out}/compare_{short}.json"
        if not os.path.exists(path):
            continue
        j = json.load(open(path))
        h, lm = j["higher_maximum"], j["dr4_local_maximum"]
        r = {"dr4_solutions": j["counts"]["dr4_solutions"], "refit": j["counts"]["refit"],
             "excluded_fewer_than_12_parameters": j["counts"].get("constrained_excluded", 0),
             **j["outcomes"],
             "higher_at_boundary": h["at_boundary"], "higher_at_boundary_e_over_0.99": h["at_boundary_e_over_0.99"],
             "higher_interior": h["interior"], "higher_interior_delta_over_5": h["interior_delta_over_5"],
             "higher_interior_other_period": h["interior_dr4_maximum_other_period"],
             "higher_interior_dr4_not_maximum": h["interior_dr4_not_maximum"],
             "dr4_not_local_maximum": lm["not_maximum"], "dr4_not_local_maximum_with_e_zero": lm["not_maximum_with_dr4_e_zero"]}
        s = pd.read_csv(f"{out}/compare_{short}_sources.csv", dtype={"source_id": str})
        miss = s[s.outcome == "missed"]
        r["missed_solutions"] = [f"{x.source_id} delta {x.delta_ln_l:.3f} P_dr4 {x.period_dr4:.1f} e_dr4 {x.eccentricity_dr4:.3f}"
                                 for x in miss.itertuples()]
        res["by_type"][kind] = r
    t = res["by_type"].values()
    res["total"] = {k: sum(x[k] for x in t) for k in ("dr4_solutions", "refit", "excluded_fewer_than_12_parameters",
                                                      "same", "higher", "missed", "higher_at_boundary",
                                                      "higher_interior", "higher_interior_delta_over_5",
                                                      "dr4_not_local_maximum")}
    return res


def verify(out):
    res = {"source": "verify_*.csv", "by_type": {}}
    worst = 0.0
    for short, kind in TYPES.items():
        path = f"{out}/verify_{short}.csv"
        if not os.path.exists(path):
            continue
        v = pd.read_csv(path)
        ours = (v.ln_l_ours_rust - v.ln_l_ours_numpy).abs()
        dr4 = (v.ln_l_dr4_rust - v.ln_l_dr4_numpy).abs()
        sign = (np.sign(v.delta_rust.round(2)) == np.sign(v.delta_numpy.round(2))).sum()
        res["by_type"][kind] = {"solutions": int(len(v)), "max_ours": float(ours.max()), "max_dr4": float(dr4.max()),
                                "sign_agrees": int(sign)}
        worst = max(worst, float(ours.max()), float(dr4.max()))
    res["max_abs_difference"] = worst
    return res


def injections(out):
    path = f"{out}/inject_summary.json"
    if not os.path.exists(path):
        return None
    res = {"source": "inject_summary.json", "by_file": {}}
    keplerian = {"draws": 0, "search_missed": 0}
    for s in json.load(open(path)):
        name = os.path.basename(s["label"])
        if "false_alarm" in s:
            res["by_file"][name + " (null)"] = {
                "draws": s["draws"], "search_missed": s["search_missed"],
                "fap_fraction": {str(r["alpha"]): r["fraction"] for r in s["false_alarm"]},
                "bic_prefers_keplerian": s["bic_prefers_keplerian"]}
            continue
        keplerian["draws"] += s["draws"]
        keplerian["search_missed"] += s["search_missed"]
        res["by_file"][name] = {
            "draws": s["draws"], "search_missed": s["search_missed"], "boundary_e": s["boundary_e"],
            "coverage": {p: c["within_1_error"] for p, c in s["coverage"].items()},
            "eccentricity_median_relative_bias": s["coverage"]["eccentricity"]["median_relative_bias"],
            "recovered_by_period_over_baseline": [(r["range"], r["draws"], r.get("recovered_fraction"))
                                                  for r in s.get("by_period_over_baseline", [])]}
    res["all_keplerian_draws"] = keplerian
    spans = pd.concat([pd.read_csv(f, usecols=["baseline_days"]) for f in glob.glob(f"{out}/inject_*.csv")
                       if not f.endswith("_null.csv")])
    res["time_span_days_median_q05_q95"] = [float(spans.baseline_days.quantile(q)) for q in (0.5, 0.05, 0.95)]
    return res


def lines_of(path, source):
    return {"source": source, "lines": open(path).read().splitlines()} if os.path.exists(path) else None


def main():
    out = sys.argv[1]
    result = {"run": out, "reproduce": reproduce(out), "stationarity": stationarity(out), "compare": compare(out),
              "verify": verify(out), "injections": injections(out),
              "search_checks": json.load(open(f"{out}/checks/search_checks.json"))
              if os.path.exists(f"{out}/checks/search_checks.json") else None,
              "masses": lines_of(f"{out}/masses.md", "masses.md"),
              "kepmodel": lines_of(f"{out}/kepmodel.md", "kepmodel.md")}
    with open(f"{out}/paper_numbers.json", "w") as f:
        json.dump(result, f, indent=1)
    md = [f"# Numbers for the note, from {out}", ""]
    for key, value in result.items():
        if key == "run" or value is None:
            continue
        md += [f"## {key} ({value.get('source', '') if isinstance(value, dict) else ''})", "", "```",
               json.dumps({k: v for k, v in value.items() if k != "source"}, indent=1) if isinstance(value, dict)
               else str(value), "```", ""]
    with open(f"{out}/paper_numbers.md", "w") as f:
        f.write("\n".join(md))
    print(f"wrote {out}/paper_numbers.md")


if __name__ == "__main__":
    main()
