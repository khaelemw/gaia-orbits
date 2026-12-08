"""Compare a refit of the DR4 exoplanet candidates with the DR4 archive.

Usage:
  python -I scripts/compare_refit.py NSS_CSV FITS_CSV AT_CSV OUT_PREFIX [--label TEXT]

NSS_CSV is gaiadr4.nss_two_body_orbit for the candidates (every column,
scripts/nss_orbits.py --candidates); FITS_CSV is `gaia-orbits orbit
--dr4` output; AT_CSV is `gaia-orbits at-solutions` on the same data, the
log-likelihood of each DR4 orbit on our measurements with the jitter and
linear parameters refitted. For sources with an Orbital or
OrbitalAlternative solution (the first if several), it writes
OUT_PREFIX.md (summary tables) and OUT_PREFIX.json (the numbers), and
OUT_PREFIX_sources.csv (one row per source, both solutions side by side).

The model ranks follow the DR4 pipeline (Sahlmann et al. 2026): BIC with
the jitter counted, the Keplerian evaluated only where the circular
periodogram's highest peak has FAP < 0.5 (Sect. 3.5), and a model only
where the data have at least its parameter count plus two visibility
periods (Sect. 3.5; 13 + 2 for one Keplerian with a jitter).
"""
import argparse
import csv
import json
import math
import statistics

MODELS = ["single", "acceleration", "jerk", "keplerian"]
# Free parameters with the jitter (Sahlmann et al. 2026, Table 1).
PARAMETERS = {"single": 6, "acceleration": 8, "jerk": 10, "keplerian": 13}
# The time span of the DR4 epoch astrometry, days (about 66 months).
BASELINE = 2000.0


def number(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def load_nss(path):
    nss = {}
    for r in csv.DictReader(open(path, newline="")):
        if r["solution_type"] in ("Orbital", "OrbitalAlternative") and number(r["period"]):
            nss.setdefault(r["source_id"], r)
    return nss


def preferred(r):
    """The model of lowest BIC among those the pipeline would evaluate."""
    vis = int(r["visibility_periods"])
    fap = number(r["false_alarm_probability"])
    allowed = [m for m in MODELS if vis >= PARAMETERS[m] + 2]
    if fap is None or fap >= 0.5:
        allowed = [m for m in allowed if m != "keplerian"]
    scored = [(number(r[f"bic_{m}"]), m) for m in allowed if number(r[f"bic_{m}"]) is not None]
    return min(scored)[1] if scored else None


def median(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def quantiles(v, qs=(0.16, 0.5, 0.84)):
    v = sorted(x for x in v if x is not None)
    if not v:
        return [None] * len(qs)
    return [v[min(len(v) - 1, int(q * len(v)))] for q in qs]


def fraction(n, m):
    return f"{n} ({100 * n / m:.1f}%)" if m else f"{n}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nss")
    p.add_argument("fits")
    p.add_argument("at")
    p.add_argument("out")
    p.add_argument("--label", default="")
    a = p.parse_args()
    nss = load_nss(a.nss)
    at = {r["source_id"]: r for r in csv.DictReader(open(a.at, newline=""))}
    fits = [r for r in csv.DictReader(open(a.fits, newline=""))]
    rows = []
    for r in fits:
        d = nss.get(r["source_id"])
        if d is None:
            continue
        ours_p, dr4_p = float(r["period"]), float(d["period"])
        se, de = number(r["period_error"]), number(d["period_error"])
        x = at.get(r["source_id"])
        gain = float(r["ln_l_keplerian"]) - float(x["ln_l_archive_orbit"]) if x else None
        rows.append({
            "source_id": r["source_id"],
            "dr4_solution_type": d["solution_type"],
            "transits": int(r["points"]),
            "visibility_periods": int(r["visibility_periods"]),
            "fap": number(r["false_alarm_probability"]),
            "preferred": preferred(r),
            "period": ours_p,
            "period_error": se,
            "dr4_period": dr4_p,
            "dr4_period_error": de,
            "eccentricity": float(r["eccentricity"]),
            "dr4_eccentricity": number(d["eccentricity"]),
            "semi_major_axis": float(r["semi_major_axis"]),
            "dr4_semi_major_axis": number(d["semi_major_axis"]),
            "jitter": float(r["jitter"]),
            "dr4_jitter": number(d["astrometric_jitter"]),
            "bic_keplerian": float(r["bic_keplerian"]),
            "dr4_bic": number(d["bic"]),
            "ln_l_gain": gain,
            "flat": r["flat"] == "1",
        })
    n = len(rows)
    log_ratio = lambda r: abs(math.log(r["period"] / r["dr4_period"]))
    p5 = sum(log_ratio(r) < math.log(1.05) for r in rows)
    p20 = sum(log_ratio(r) < math.log(1.20) for r in rows)
    sig3 = sum(1 for r in rows if r["period_error"] and r["dr4_period_error"]
               and abs(r["period"] - r["dr4_period"]) < 3 * math.hypot(r["period_error"], r["dr4_period_error"]))
    e01 = sum(1 for r in rows if r["dr4_eccentricity"] is not None and abs(r["eccentricity"] - r["dr4_eccentricity"]) < 0.1)
    fap_pass = sum(1 for r in rows if r["fap"] is not None and r["fap"] < 0.5)
    prefs = {m: sum(r["preferred"] == m for r in rows) for m in MODELS}
    gains = [r["ln_l_gain"] for r in rows if r["ln_l_gain"] is not None]
    at_least = sum(g >= -0.5 for g in gains)
    better = [r for r in rows if r["ln_l_gain"] is not None and r["ln_l_gain"] > 5]
    better_long = sum(r["period"] > BASELINE for r in better)
    edge_e = sum(r["eccentricity"] > 0.95 for r in rows)
    long = sum(r["period"] > BASELINE for r in rows)
    dr4_long = sum(r["dr4_period"] > BASELINE for r in rows)
    agree = [r for r in rows if log_ratio(r) < math.log(1.05)]
    jit_ratio = [r["jitter"] / r["dr4_jitter"] for r in agree if r["dr4_jitter"] and r["dr4_jitter"] > 0.005]
    jit_diff = [r["jitter"] - r["dr4_jitter"] for r in agree if r["dr4_jitter"] is not None]
    a_ratio = [r["semi_major_axis"] / r["dr4_semi_major_axis"] for r in agree if r["dr4_semi_major_axis"]]
    summary = {
        "label": a.label,
        "fitted": len(fits),
        "with_dr4_orbit": n,
        "period_within_5pct": p5,
        "period_within_20pct": p20,
        "period_within_3sigma": sig3,
        "eccentricity_within_0.1": e01,
        "fap_below_0.5": fap_pass,
        "preferred_model": prefs,
        "ln_l_compared": len(gains),
        "ln_l_at_least_dr4": at_least,
        "ln_l_better_by_5": len(better),
        "ln_l_better_by_5_beyond_baseline": better_long,
        "ln_l_gain_quantiles_16_50_84": quantiles(gains),
        "period_beyond_baseline": long,
        "dr4_period_beyond_baseline": dr4_long,
        "eccentricity_above_0.95": edge_e,
        "jitter_minus_dr4_quantiles_where_periods_agree": quantiles(jit_diff),
        "jitter_ratio_median_where_periods_agree_and_dr4_above_0.005": median(jit_ratio),
        "semi_major_axis_ratio_quantiles_where_periods_agree": quantiles(a_ratio),
    }
    with open(a.out + ".json", "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(a.out + "_sources.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    q = lambda v: ", ".join("-" if x is None else f"{x:.3g}" for x in v)
    lines = [
        f"# Refit against DR4 {a.label}".rstrip(),
        "",
        f"{len(fits)} sources fitted, {n} with a DR4 Orbital or OrbitalAlternative solution.",
        "",
        "| Measure | Sources |",
        "|---|---|",
        f"| Period within 5% of DR4 | {fraction(p5, n)} |",
        f"| Period within 20% of DR4 | {fraction(p20, n)} |",
        f"| Period within 3 sigma (errors in quadrature) | {fraction(sig3, n)} |",
        f"| Eccentricity within 0.1 of DR4 | {fraction(e01, n)} |",
        f"| Circular periodogram FAP < 0.5 | {fraction(fap_pass, n)} |",
        f"| Period beyond {BASELINE:.0f} d: ours, DR4 | {fraction(long, n)}, {fraction(dr4_long, n)} |",
        f"| Eccentricity above 0.95 | {fraction(edge_e, n)} |",
        "",
        "Model of lowest BIC (jitter counted; Keplerian only where FAP < 0.5; visibility periods >= k + 2):",
        "",
        "| Model | Sources |",
        "|---|---|",
    ] + [f"| {m} | {fraction(prefs[m], n)} |" for m in MODELS] + [
        f"| none allowed | {fraction(n - sum(prefs.values()), n)} |",
        "",
        "Our best orbit against DR4's orbit on the same data (ln L, jitter and linear parameters refitted at DR4's P, e, T):",
        "",
        "| Measure | Sources |",
        "|---|---|",
        f"| Compared | {len(gains)} |",
        f"| Ours at least as likely (gain >= -0.5) | {fraction(at_least, len(gains))} |",
        f"| Ours better by more than 5 in ln L | {fraction(len(better), len(gains))} |",
        f"| ... of which with P beyond {BASELINE:.0f} d | {fraction(better_long, len(better))} |",
        f"| Gain quantiles (16, 50, 84%) | {q(quantiles(gains))} |",
        "",
        f"Where the periods agree within 5% ({len(agree)} sources): jitter minus DR4's (16, 50, 84%) {q(quantiles(jit_diff))} mas;"
        f" median jitter ratio (DR4 jitter > 0.005 mas) {q([median(jit_ratio)])};"
        f" semi-major axis ratio (16, 50, 84%) {q(quantiles(a_ratio))}.",
        "",
    ]
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
