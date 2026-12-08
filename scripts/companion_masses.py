"""Companion masses from DR4's orbits and from ours, with the same host mass.

Usage:
  python -I scripts/companion_masses.py NSS_CSV MASSES_CSV OUT_PREFIX TYPE=FITS[,FITS]=SOURCES_CSV [...]

For each refitted solution, the dark-companion mass M2 (companion flux
neglected) from the photocentre's mass function,
  a0^3 / P^2 = M2^3 / (M1 + M2)^2
with a0 = semi_major_axis / parallax in au, P in years and masses in solar
masses (Gaia Collaboration, Segransan et al. 2026, Sect. 3.1, eq. 3 with
beta = 0), solved for M2 by bisection. M1 is DR4's host mass, the `m1` of
gaiadr4.nss_masses (row ORBITAL_M1; nss_masses_supp where the main table has
none). DR4's M2 uses its published period, semi-major axis and parallax; ours
our refit's. Only the orbit differs.

DR4's candidate classes are operational intervals of this mass (Sect. 3.6):
Gaia-ASOI below 30 Jupiter masses, Gaia-BDASOI from 30 to 100. Reported:
how many solutions change interval between DR4's orbit and ours, by outcome
of the likelihood comparison (SOURCES_CSV from compare_headline.py). As a
check of the formula, DR4's own M2 from its orbit is compared with nss_masses
`m2` where DR4's flux ratio is zero.

Writes OUT_PREFIX.csv and OUT_PREFIX.md.
"""
import sys

import numpy as np
import pandas as pd

# IAU 2015 nominal: (GM_J / GM_sun) = 1.2668653e17 / 1.3271244e20.
MJUP_IN_MSUN = 1.2668653e17 / 1.3271244e20
DAYS_PER_YEAR = 365.25
EDGES = (30.0, 100.0)  # Jupiter masses (Sect. 3.6)


def m2_dark(a0_mas, plx_mas, period_d, m1):
    """Dark-companion mass, solar masses; NaN where undefined."""
    if not (np.isfinite(a0_mas) and np.isfinite(plx_mas) and np.isfinite(period_d) and np.isfinite(m1)) \
            or a0_mas <= 0 or plx_mas <= 0 or period_d <= 0 or m1 <= 0:
        return np.nan
    f = (a0_mas / plx_mas) ** 3 / (period_d / DAYS_PER_YEAR) ** 2
    lo, hi = 0.0, 1.0
    while hi**3 / (m1 + hi) ** 2 < f:
        hi *= 2
        if hi > 1e6:
            return np.nan
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid**3 / (m1 + mid) ** 2 < f:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def interval(m_jup):
    if not np.isfinite(m_jup):
        return "undefined"
    if m_jup < EDGES[0]:
        return "below 30"
    return "30-100" if m_jup < EDGES[1] else "above 100"


def main():
    nss_path, masses_path, prefix, *runs = sys.argv[1:]
    nss = pd.read_csv(nss_path)
    masses = pd.read_csv(masses_path)
    orbital = masses[masses.combination_method == "ORBITAL_M1"]
    main_rows = orbital[orbital.table == "nss_masses"]
    m1 = main_rows.groupby("source_id").m1.median()
    supp = orbital[orbital.table == "nss_masses_supp"].groupby("source_id").m1.median()
    m1 = pd.concat([m1, supp[~supp.index.isin(m1.index)]])
    out = []
    for run in runs:
        kind, fits, sources = run.split("=")
        fit = pd.concat([pd.read_csv(p) for p in fits.split(",")]).drop_duplicates("source_id").set_index("source_id")
        src = pd.read_csv(sources).set_index("source_id")
        dr4 = nss[nss.solution_type == kind].drop_duplicates("source_id").set_index("source_id")
        for sid, s in src.iterrows():
            if sid not in fit.index or sid not in dr4.index:
                continue
            d, f = dr4.loc[sid], fit.loc[sid]
            host = m1.get(sid, np.nan)
            m_dr4 = m2_dark(d.semi_major_axis, d.parallax, d.period, host) / MJUP_IN_MSUN
            m_ours = m2_dark(f.semi_major_axis, f.parallax, f.period, host) / MJUP_IN_MSUN
            # Our orbit at an edge of the search (compare_headline.at_boundary):
            # e -> 1 or the period at 1 or 50,000 d, where a0 and so M2 are
            # not constrained; reported apart.
            edge = s.eccentricity_ours > 0.99 or s.period_ours <= 1.001 or s.period_ours >= 50_000 * 0.999
            out.append({"source_id": sid, "solution_type": kind, "outcome": s.outcome, "delta_ln_l": s.delta_ln_l,
                        "boundary": bool(edge), "m1": host, "m2_dark_dr4_mjup": m_dr4, "m2_dark_ours_mjup": m_ours,
                        "interval_dr4": interval(m_dr4), "interval_ours": interval(m_ours)})
    o = pd.DataFrame(out)
    o.to_csv(prefix + ".csv", index=False)
    lines = ["# Dark-companion masses: DR4's orbit and ours, same host mass", ""]
    # The formula against DR4's own M2 (nss_masses m2, ORBITAL_M1; its flux
    # ratio is not given for these rows, and m2 is the median of DR4's
    # sampled masses, so close but not identical agreement is expected).
    chk = masses[masses.combination_method == "ORBITAL_M1"].drop_duplicates("source_id").set_index("source_id")
    for kind, g in o.groupby("solution_type"):
        g = g[g.source_id.isin(chk.index)].drop_duplicates("source_id").set_index("source_id")
        rel = (g.m2_dark_dr4_mjup * MJUP_IN_MSUN / chk.loc[g.index, "m2"] - 1).abs().dropna()
        if len(rel):
            lines.append(f"Check, {kind}: M2 from DR4's orbit / nss_masses m2, {len(rel)} sources: |ratio - 1| "
                         f"median {rel.median():.2e}, 90% {rel.quantile(0.9):.2e}.")
    lines += ["", "| type | outcome | solutions | with host mass | our orbit at an edge | interior: interval changed "
              "| interior: changed with Delta ln L > 5 |", "|---|---|---|---|---|---|---|"]
    for (kind, outcome), g in o.groupby(["solution_type", "outcome"]):
        h = g[np.isfinite(g.m1)]
        inside = h[~h.boundary]
        changed = inside[inside.interval_dr4 != inside.interval_ours]
        lines.append(f"| {kind} | {outcome} | {len(g)} | {len(h)} | {int(h.boundary.sum())} | {len(changed)} "
                     f"| {(changed.delta_ln_l > 5).sum()} |")
    lines.append("")
    strong = o[(o.interval_dr4 != o.interval_ours) & (o.delta_ln_l > 5) & np.isfinite(o.m1) & ~o.boundary]
    if len(strong):
        lines += ["Interval changes where our orbit is better by Delta ln L > 5:", "",
                  "| source_id | type | M2 DR4 (MJ) | M2 ours (MJ) | Delta ln L |", "|---|---|---|---|---|"]
        for r in strong.itertuples():
            lines.append(f"| {r.source_id} | {r.solution_type} | {r.m2_dark_dr4_mjup:.1f} | {r.m2_dark_ours_mjup:.1f} | {r.delta_ln_l:.1f} |")
    open(prefix + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
