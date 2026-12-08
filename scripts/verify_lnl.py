"""Check gaia-orbits' likelihoods with an independent implementation.

For each refitted source, recompute ln L at our orbit (P, e, t_p) and at
DR4's, on the transits scripts/reproduce_nss.py builds from the solution's
own epoch flags (the data path that reproduces DR4's published statistics),
with numpy's least squares for the nine linear parameters and scipy's bounded
scalar search for the jitter (Sahlmann et al. 2026, eqs. 15-19). Nothing is
shared with rustellar or gaia-orbits but the input files.

With --dr4-errors (the binary pipeline's solutions, Orbital and
OrbitalPoorlyConstrained) each transit's error is that pipeline's: times the
TUWE where the solution is flagged tuwe_uncertainty_rescaled, and the
published jitter added in quadrature, held fixed (Arenou et al. 2026, Sects.
2.3, 2.5.2); ln L is then -chi^2 / 2 less its constant normalisation.

The model follows the solution type (Sahlmann et al. 2026, Table 1): an
acceleration (OrbitalAlternativeAcceleration) or a jerk
(OrbitalAlternativeJerk) under the orbit, or two orbits
(OrbitalAlternativeMultiple, the second from period2, eccentricity2,
t_periastron2), every orbit's four Thiele-Innes constants linear. The
polynomial terms are dt^2 / 2 and dt^3 / 6; DR4's constant offsets (eqs.
2-3) span the same columns, so ln L is the same. A table with no radial
velocity (nss_multiple_orbits) takes its sources' from --rv-from, as
scripts/reproduce_nss.py does.

Usage:
  python -I scripts/verify_lnl.py NSS_CSV FITS_CSV AT_CSV EPOCH_DIR[,DIR] FLAGS_DIR OUT_CSV [--limit N]
      [--type TYPE] [--dr4-errors] [--rv-from CSV[,CSV]]
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reproduce_nss as rn  # noqa: E402

# J2017.5 minus J2010.0, days: our t_periastron is days since J2010.0.
OFFSET = 7.5 * 365.25


# The degree of the motion under the orbits, and the number of orbits.
MODELS = {"OrbitalAlternativeAcceleration": (2, 1), "OrbitalAlternativeJerk": (3, 1),
          "OrbitalAlternativeMultiple": (1, 2)}


def profile_ln_l(t, w, s, psi, f, orbits, fixed=False, degree=1):
    """ln L at the orbits [(P, e, t_p)] (t_p from J2017.5) on a motion of
    `degree` with the linear parameters and the jitter at their best."""
    sp, cp = np.sin(psi), np.cos(psi)
    dt = t / 365.25
    cols = [sp, cp, f, sp * dt, cp * dt]
    if degree >= 2:
        cols += [sp * dt**2 / 2, cp * dt**2 / 2]
    if degree >= 3:
        cols += [sp * dt**3 / 6, cp * dt**3 / 6]
    for period, e, tp in orbits:
        ecc = rn.kepler(2 * np.pi * (t - tp) / period, e)
        x = np.cos(ecc) - e
        y = math.sqrt(1 - e * e) * np.sin(ecc)
        cols += [sp * x, sp * y, cp * x, cp * y]
    a = np.column_stack(cols)

    def m2lnl(j):
        var = s**2 + j * j
        wt = 1 / np.sqrt(var)
        beta, *_ = np.linalg.lstsq(a * wt[:, None], w * wt, rcond=None)
        r = w - a @ beta
        return float(np.sum(r * r / var) + np.sum(np.log(2 * np.pi * var)))

    if fixed:
        return -0.5 * m2lnl(0.0)
    # The jitter's -2 ln L is searched on [0, 5 mas], then checked at 0.
    best = minimize_scalar(m2lnl, bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-9})
    return -0.5 * min(best.fun, m2lnl(0.0))


def main():
    ap = argparse.ArgumentParser()
    for name in ("nss", "fits", "at", "epoch_dir", "flags_dir", "out"):
        ap.add_argument(name)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--type", default="OrbitalAlternative")
    ap.add_argument("--dr4-errors", action="store_true")
    ap.add_argument("--rv-from")
    a = ap.parse_args()
    degree, count = MODELS.get(a.type, (1, 1))
    nss = pd.read_csv(a.nss)
    if a.rv_from and "rv_used_in_astrometry" not in nss.columns:
        nss["rv_used_in_astrometry"] = np.nan
        for path in a.rv_from.split(","):
            other = pd.read_csv(path)
            col = "rv_used_in_astrometry" if "rv_used_in_astrometry" in other.columns else "radial_velocity"
            rv = other.dropna(subset=[col]).drop_duplicates("source_id").set_index("source_id")[col]
            missing = nss.rv_used_in_astrometry.isna()
            nss.loc[missing, "rv_used_in_astrometry"] = nss.loc[missing, "source_id"].map(rv)
    nss = nss[nss.solution_type == a.type].drop_duplicates("source_id").set_index("source_id")
    fits = pd.concat([pd.read_csv(p) for p in a.fits.split(",")]).drop_duplicates("source_id")
    at = pd.concat([pd.read_csv(p) for p in a.at.split(",")]).drop_duplicates("source_id").set_index("source_id")
    out = []
    for i, r in enumerate(fits.itertuples()):
        if a.limit and i >= a.limit:
            break
        sid = r.source_id
        if sid not in nss.index or sid not in at.index or not np.isfinite(r.ln_l_keplerian):
            continue
        d = nss.loc[sid]
        ep = next((os.path.join(e, f"{sid}.csv") for e in a.epoch_dir.split(",")
                   if os.path.exists(os.path.join(e, f"{sid}.csv"))), None)
        if ep is None:
            continue
        flags = pd.read_csv(os.path.join(a.flags_dir, f"{sid}.csv"), dtype={"al_ccd_used": str})
        flags = flags[flags.solution_type == a.type]
        epoch = pd.read_csv(ep)
        t, w, s, psi, f, _ = rn.transits(epoch, flags, flags.solution_id.iloc[0], d.ra, d.dec, False)
        w = w - rn.perspective(d, t, psi, f)
        if a.dr4_errors:
            if d.get("tuwe_uncertainty_rescaled") in (True, "True", "true", 1):
                s = s * d.tuwe
            jit = rn.value(d, "astrometric_jitter")
            s = np.hypot(s, 0.0 if np.isnan(jit) else jit)
        e_dr4 = 0.0 if np.isnan(d.eccentricity) else d.eccentricity
        mine = [(r.period, r.eccentricity, r.t_periastron - OFFSET)]
        dr4 = [(d.period, e_dr4, d.t_periastron)]
        if count == 2:
            mine.append((r.period2, r.eccentricity2, r.t_periastron2 - OFFSET))
            e2 = 0.0 if np.isnan(d.eccentricity2) else d.eccentricity2
            dr4.append((d.period2, e2, d.t_periastron2))
        ours = profile_ln_l(t, w, s, psi, f, mine, a.dr4_errors, degree)
        theirs = profile_ln_l(t, w, s, psi, f, dr4, a.dr4_errors, degree)
        out.append({"source_id": sid, "ln_l_ours_rust": r.ln_l_keplerian, "ln_l_ours_numpy": ours,
                    "ln_l_dr4_rust": at.loc[sid].ln_l_archive_orbit, "ln_l_dr4_numpy": theirs,
                    "delta_rust": r.ln_l_keplerian - at.loc[sid].ln_l_archive_orbit, "delta_numpy": ours - theirs})
    o = pd.DataFrame(out)
    o.to_csv(a.out, index=False)
    for k in ("ours", "dr4"):
        diff = (o[f"ln_l_{k}_rust"] - o[f"ln_l_{k}_numpy"]).abs()
        print(f"{k}: {len(o)} sources, |rust - numpy| median {diff.median():.2e}, max {diff.max():.2e}")
    agree = (np.sign(o.delta_rust.round(2)) == np.sign(o.delta_numpy.round(2))).sum()
    print(f"sign of Delta ln L (to 0.01) agrees for {agree} of {len(o)}")


if __name__ == "__main__":
    main()
