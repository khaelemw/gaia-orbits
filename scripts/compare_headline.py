"""The headline comparison: our refit of the DR4 exoplanet pipeline's
OrbitalAlternative solutions, on exactly the data each used.

Usage:
  python -I scripts/compare_headline.py NSS_CSV FITS_CSV[,FITS_CSV] AT_CSV[,AT_CSV] OUT_PREFIX [--type TYPE]

TYPE is OrbitalAlternative (default; the exoplanet pipeline, jitter fitted by
maximum likelihood) or Orbital / OrbitalPoorlyConstrained (the binary
pipeline). For the binary pipeline FITS_CSV and AT_CSV are run with
`--no-jitter --dr4-errors`: that pipeline's own chi^2 with its own weights
(errors times the TUWE where rescaled, the published jitter in quadrature,
held fixed; Arenou et al. 2026, Sects. 2.3, 2.5.2), at which every published
12-parameter binary solution is stationary (scripts/stationarity.py) and
-2 ln L equals the reproduced chi^2 plus its normalisation. Its solutions
with fewer than 12 parameters (circular or face-on fits, Sect. 2.5.2) are
left out: our orbit frees what they hold fixed. The binary pipeline searched
periods above 10 d only (Sect. 2.5.2), which is reported.

The exoplanet pipeline's other Keplerian models (Sahlmann et al. 2026,
Table 1) are compared the same way, each with its own model in both fits:
OrbitalAlternativeAcceleration and OrbitalAlternativeJerk (an acceleration or
a jerk under the orbit), and OrbitalAlternativeMultiple (two orbits). For two
orbits, ours and DR4's are each taken in increasing period and compared in
that order; the parameters compared are the shorter-period orbit's, and the
longer one's period and eccentricity are reported alongside.

NSS_CSV: gaiadr4.nss_two_body_orbit for the candidates (scripts/nss_orbits.py
--candidates). FITS_CSV: `gaia-orbits orbit --nss-flags ... --nss-type
OrbitalAlternative` output. AT_CSV: `gaia-orbits at-solutions` with the same
options, ln L and a local ascent from each DR4 orbit (-2 ln L of each DR4 orbit on the same data with the jitter and the
linear parameters profiled; on these data it equals -2 ln L at DR4's
published parameters (scripts/reproduce_nss.py; the two agree to 1e-4 or
better for every solution), so it is DR4's own maximum of the likelihood
(Sahlmann et al. 2026, eqs. 15-19). The ascent from it, with the same
likelihood and steps as the refinement, tests whether it is a local maximum
as published (Sect. 3: "maximum-likelihood estimator").

Both maxima are of the same likelihood on the same measurements, so
Delta ln L = ln L(ours) - ln L(DR4) says, per source, whether our search
found DR4's maximum (|Delta| <= TOL), a higher one (Delta > TOL), or missed it
(Delta < -TOL). Parameters are compared where the maxima are the same.

Writes OUT_PREFIX.md, OUT_PREFIX.json and OUT_PREFIX_sources.csv.
"""
import argparse
import csv
import json
import math
import statistics
import sys

# Same maximum: ln L within this (the optimisers' tolerance is far smaller;
# see the reproduction).
TOL = 0.01
MODELS = ["single", "acceleration", "jerk", "keplerian"]
# Free parameters with the jitter (Sahlmann et al. 2026, Table 1); the
# Keplerian model's is the fit's own (13, 15, 17 or 20).
PARAMETERS = {"single": 6, "acceleration": 8, "jerk": 10, "keplerian": 13}
TWO_ORBITS = "OrbitalAlternativeMultiple"
# The orbit's columns that the second orbit has with a 2 after the name.
ORBIT_COLUMNS = ("period", "eccentricity", "t_periastron", "semi_major_axis", "inclination", "arg_periastron",
                 "pos_ascending_node")


def by_period(d):
    """A two-orbit DR4 row with its orbits in increasing period."""
    if number(d.get("period2")) is None or number(d["period"]) <= number(d["period2"]):
        return d
    d = dict(d)
    for c in ORBIT_COLUMNS:
        for suffix in ("", "_error"):
            a, b = c + suffix, c + "2" + suffix
            if a in d and b in d:
                d[a], d[b] = d[b], d[a]
    return d


def number(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def rows(paths):
    out = {}
    for path in paths.split(","):
        for r in csv.DictReader(open(path, newline="")):
            out.setdefault(r["source_id"], r)
    return out


def preferred(r):
    """The model of lowest BIC the pipeline would evaluate (Sect. 3.5):
    at least its parameters plus two visibility periods, and the Keplerian
    only where the circular periodogram's FAP < 0.5."""
    vis = int(r["visibility_periods"])
    fap = number(r["false_alarm_probability"])
    k = dict(PARAMETERS)
    if number(r.get("keplerian_parameters")) is not None:
        k["keplerian"] = int(float(r["keplerian_parameters"])) + 1
    allowed = [m for m in MODELS if vis >= k[m] + 2]
    if fap is None or fap >= 0.5:
        allowed = [m for m in allowed if m != "keplerian"]
    scored = [(number(r[f"bic_{m}"]), m) for m in allowed if number(r[f"bic_{m}"]) is not None]
    return min(scored)[1] if scored else None


# The searched periods, days (Sahlmann et al. 2026, Sect. 3.3).
PERIODS = (1.0, 50_000.0)


def at_boundary(r):
    """Our orbit at an edge of the parameter space: e > 0.99, or the period
    within 0.1% of the searched range's ends."""
    edge = False
    for p, e in ((r["period_ours"], r["eccentricity_ours"]), (r.get("period2_ours"), r.get("eccentricity2_ours"))):
        if p is not None and e is not None:
            edge = edge or e > 0.99 or p <= PERIODS[0] * 1.001 or p >= PERIODS[1] * 0.999
    return edge


def quantiles(v, qs=(0.05, 0.16, 0.5, 0.84, 0.95)):
    v = sorted(v)
    if not v:
        return {}
    return {f"q{int(q * 100):02d}": v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))] for q in qs}


def main():
    ap = argparse.ArgumentParser()
    for name in ("nss", "fits", "at", "prefix"):
        ap.add_argument(name)
    ap.add_argument("--type", default="OrbitalAlternative")
    args = ap.parse_args()
    nss_path, fits_paths, at_paths, prefix, kind = args.nss, args.fits, args.at, args.prefix, args.type
    binary = kind in ("Orbital", "OrbitalPoorlyConstrained")
    nss = {}
    for r in csv.DictReader(open(nss_path, newline="")):
        if r["solution_type"] == kind:
            nss.setdefault(r["source_id"], by_period(r) if kind == TWO_ORBITS else r)
    fits, at = rows(fits_paths), rows(at_paths)
    per_source = []
    counts = {"dr4_solutions": len(nss), "refit": 0, "no_refit": 0, "no_dr4_likelihood": 0}
    if binary:
        counts["constrained_excluded"] = 0
    for sid, d in nss.items():
        if binary and bin(int(d["bit_index"])).count("1") - 1 < 12:
            counts["constrained_excluded"] += 1
            continue
        f, a = fits.get(sid), at.get(sid)
        if f is None:
            counts["no_refit"] += 1
            continue
        if a is None:
            counts["no_dr4_likelihood"] += 1
            continue
        counts["refit"] += 1
        ln_ours, ln_dr4 = number(f["ln_l_keplerian"]), number(a["ln_l_archive_orbit"])
        if ln_ours is None or ln_dr4 is None:
            counts["no_keplerian_likelihood"] = counts.get("no_keplerian_likelihood", 0) + 1
            continue
        delta = ln_ours - ln_dr4
        ascended = number(a.get("ln_l_ascended"))
        p_ours, p_dr4 = number(f["period"]), number(d["period"])
        row = {
            "source_id": sid, "points": int(f["points"]), "delta_ln_l": delta,
            "outcome": "same" if abs(delta) <= TOL else ("higher" if delta > 0 else "missed"),
            # Whether DR4's solution is a local maximum: the gain of a local
            # ascent from it on the same likelihood (gaia-orbits at-solutions).
            "ascent_gain": None if ascended is None else ascended - ln_dr4,
            "dr4_local_maximum": None if ascended is None else ascended - ln_dr4 <= TOL,
            "eccentricity_ascended": number(a.get("eccentricity_ascended")),
            "period_dr4": p_dr4, "period_ours": p_ours, "period_ratio": p_ours / p_dr4,
            "eccentricity_dr4": number(d["eccentricity"]), "eccentricity_ours": number(f["eccentricity"]),
            "fap": number(f["false_alarm_probability"]), "preferred": None if binary else preferred(f),
            "flat": f["flat"],
        }
        if kind == TWO_ORBITS:
            p2o, p2d = number(f.get("period2")), number(d.get("period2"))
            row.update({"period2_dr4": p2d, "period2_ours": p2o,
                        "period2_ratio": p2o / p2d if None not in (p2o, p2d) else None,
                        "eccentricity2_dr4": number(d.get("eccentricity2")),
                        "eccentricity2_ours": number(f.get("eccentricity2")),
                        "delta_ln_l_one_orbit": None if number(f.get("ln_l_one_orbit")) is None
                        else ln_ours - number(f["ln_l_one_orbit"])})
        for ours, theirs in [("period", "period"), ("eccentricity", "eccentricity"),
                             ("semi_major_axis", "semi_major_axis"), ("parallax", "parallax"),
                             ("inclination", "inclination")]:
            vo, eo = number(f[ours]), number(f[f"{ours}_error"])
            vd, ed = number(d[theirs]), number(d[f"{theirs}_error"])
            row[f"{ours}_pull"] = (vo - vd) / ed if None not in (vo, vd, ed) and ed > 0 else None
            row[f"{ours}_error_ratio"] = eo / ed if None not in (eo, ed) and ed > 0 else None
        jo, jd = number(f["jitter"]), number(d["astrometric_jitter"])
        row["jitter_ours"], row["jitter_dr4"] = jo, jd
        per_source.append(row)

    n = len(per_source)
    by = {k: [r for r in per_source if r["outcome"] == k] for k in ("same", "higher", "missed")}
    summary = {"counts": counts, "tolerance_ln_l": TOL,
               "outcomes": {k: len(v) for k, v in by.items()}}
    same = by["same"]
    summary["same_maximum"] = {
        "period_within_0.1pct": sum(abs(r["period_ratio"] - 1) < 1e-3 for r in same),
        **({"both_periods_within_0.1pct": sum(abs(r["period_ratio"] - 1) < 1e-3 and r["period2_ratio"] is not None
                                              and abs(r["period2_ratio"] - 1) < 1e-3 for r in same)}
           if kind == TWO_ORBITS else {}),
        "eccentricity_within_0.01": sum(abs(r["eccentricity_ours"] - r["eccentricity_dr4"]) < 0.01 for r in same),
    }
    if not binary:
        summary["same_maximum"]["jitter_within_1e-3_mas"] = sum(
            None not in (r["jitter_ours"], r["jitter_dr4"]) and abs(r["jitter_ours"] - r["jitter_dr4"]) < 1e-3 for r in same)
    for k in ("period", "eccentricity", "semi_major_axis", "parallax", "inclination"):
        pulls = [r[f"{k}_pull"] for r in same if r[f"{k}_pull"] is not None]
        ratios = [r[f"{k}_error_ratio"] for r in same if r[f"{k}_error_ratio"] is not None]
        summary["same_maximum"][f"{k}_pull"] = quantiles(pulls)
        summary["same_maximum"][f"{k}_error_ratio"] = quantiles(ratios)
    higher = by["higher"]
    # Where our maximum is higher: at an edge, mostly e -> 1 (no interior
    # maximum; the orbit degenerates), from a DR4 solution that is not itself
    # a maximum (the ascent from it gains), or another interior maximum
    # (same period within 5%, or another period). Delta ln L > 5 is
    # Delta BIC > 10 between models with the same parameters, "very strong"
    # on the scale of Kass & Raftery (1995).
    boundary = [r for r in higher if at_boundary(r)]
    interior = [r for r in higher if not at_boundary(r)]
    summary["higher_maximum"] = {
        "delta_ln_l": quantiles([r["delta_ln_l"] for r in higher]),
        "delta_over_5": sum(r["delta_ln_l"] > 5 for r in higher),
        "at_boundary": len(boundary),
        "at_boundary_e_over_0.99": sum(r["eccentricity_ours"] > 0.99 for r in boundary),
        "interior": len(interior),
        "interior_dr4_not_maximum": sum(r["dr4_local_maximum"] is False for r in interior),
        "interior_dr4_maximum_same_period_5pct": sum(r["dr4_local_maximum"] is True and abs(r["period_ratio"] - 1) < 0.05
                                                     for r in interior),
        "interior_dr4_maximum_other_period": sum(r["dr4_local_maximum"] is True and abs(r["period_ratio"] - 1) >= 0.05
                                                 for r in interior),
        "interior_delta_over_5": sum(r["delta_ln_l"] > 5 for r in interior),
        # The binary pipeline's grid stopped at 10 d (Arenou et al. 2026, Sect. 2.5.2).
        "interior_period_below_10d": sum(r["period_ours"] < 10 for r in interior),
    }
    missed = by["missed"]
    summary["missed_maximum"] = {
        "delta_ln_l": quantiles([r["delta_ln_l"] for r in missed]),
        "period_within_5pct": sum(abs(r["period_ratio"] - 1) < 0.05 for r in missed),
    }
    asc = [r for r in per_source if r["dr4_local_maximum"] is not None]
    not_max = [r for r in asc if not r["dr4_local_maximum"]]
    summary["dr4_local_maximum"] = {
        "tested": len(asc), "local_maximum": len(asc) - len(not_max), "not_maximum": len(not_max),
        "not_maximum_with_dr4_e_zero": sum(r["eccentricity_dr4"] == 0 for r in not_max),
        "dr4_e_zero": sum(r["eccentricity_dr4"] == 0 for r in asc),
        "not_maximum_ascent_gain": quantiles([r["ascent_gain"] for r in not_max]),
        "not_maximum_gain_over_1": sum(r["ascent_gain"] > 1 for r in not_max),
        "not_maximum_ascended_to_e_over_0.99": sum((r["eccentricity_ascended"] or 0) > 0.99 for r in not_max),
    }
    summary["type"] = kind
    summary["model_choice"] = None if binary else {
        "fap_below_0.5": sum((r["fap"] or 1) < 0.5 for r in per_source),
        "preferred": {m: sum(r["preferred"] == m for r in per_source) for m in MODELS},
    }

    with open(prefix + "_sources.csv", "w", newline="") as fh:
        if per_source:
            w = csv.DictWriter(fh, fieldnames=list(per_source[0]))
            w.writeheader()
            w.writerows(per_source)
    with open(prefix + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    lines = [f"# Refit of DR4 {kind} solutions on their own data\n",
             f"DR4 {kind} solutions: {counts['dr4_solutions']}; refitted: {counts['refit']} "
             f"(no refit: {counts['no_refit']}, no DR4 likelihood: {counts['no_dr4_likelihood']}).\n",
             f"| Outcome (|Delta ln L| <= {TOL}) | Sources | Share |", "|---|---|---|"]
    for k in ("same", "higher", "missed"):
        lines.append(f"| {k} | {len(by[k])} | {len(by[k]) / n:.1%} |" if n else f"| {k} | 0 | |")
    lines.append("\n```json\n" + json.dumps(summary, indent=1) + "\n```")
    open(prefix + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
