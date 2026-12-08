"""Score orbit fits against the DR4 archive's solutions for the same sources.

Usage:
  python -I scripts/compare_dr4.py NSS_CSV FITS_CSV [FITS_CSV ...]

NSS_CSV is gaiadr4.nss_two_body_orbit for the sources (one row per
solution; Orbital or OrbitalAlternative used, the first if several). For
each FITS_CSV (from `gaia-orbits orbit`) it prints how many sources were
fitted, how many ran to the edge (e > 0.99 or P at the top of the searched
range), how many have undefined errors, and how often the period and
eccentricity agree with the archive's: within 5% and 20% in period, within
0.1 in e, and within 3 sigma (the two errors in quadrature) in period.
"""
import csv
import math
import sys


def load_nss(path):
    nss = {}
    for r in csv.DictReader(open(path)):
        if r["solution_type"] in ("Orbital", "OrbitalAlternative") and r["period"]:
            nss.setdefault(r["source_id"], r)
    return nss


def number(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def score(nss, path, top=20_000.0):
    rows = [r for r in csv.DictReader(open(path)) if r.get("pmdec_error") is not None]
    n = len(rows)
    edge = sum(1 for r in rows if float(r["eccentricity"]) > 0.99 or float(r["period"]) > 0.99 * top)
    flat = sum(1 for r in rows if r.get("flat") == "1" or number(r["period_error"]) is None)
    both = [(r, nss[r["source_id"]]) for r in rows if r["source_id"] in nss]
    within = lambda f: sum(1 for r, d in both if f(r, d))
    p5 = within(lambda r, d: abs(math.log(float(r["period"]) / float(d["period"]))) < math.log(1.05))
    p20 = within(lambda r, d: abs(math.log(float(r["period"]) / float(d["period"]))) < math.log(1.20))
    e1 = within(lambda r, d: d["eccentricity"] and abs(float(r["eccentricity"]) - float(d["eccentricity"])) < 0.1)

    def sigma3(r, d):
        se, de = number(r["period_error"]), number(d["period_error"])
        if se is None or de is None:
            return False
        return abs(float(r["period"]) - float(d["period"])) < 3 * math.hypot(se, de)

    s3 = within(sigma3)
    m = max(len(both), 1)
    print(f"{path}: {n} fitted, {edge} at the edge, {flat} without errors; against DR4 ({len(both)}): "
          f"P within 5% {p5} ({100 * p5 / m:.1f}%), within 20% {p20} ({100 * p20 / m:.1f}%), "
          f"within 3 sigma {s3} ({100 * s3 / m:.1f}%), |de| < 0.1 {e1} ({100 * e1 / m:.1f}%)")


def main():
    nss = load_nss(sys.argv[1])
    for path in sys.argv[2:]:
        score(nss, path)


if __name__ == "__main__":
    sys.exit(main())
