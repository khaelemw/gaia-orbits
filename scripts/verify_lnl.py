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

Usage:
  python -I scripts/verify_lnl.py NSS_CSV FITS_CSV AT_CSV EPOCH_DIR[,DIR] FLAGS_DIR OUT_CSV [--limit N]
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


def profile_ln_l(t, w, s, psi, f, period, e, tp, fixed=False):
    """ln L at (P, e, t_p) (t_p from J2017.5) with the linear parameters and the jitter at their best."""
    ecc = rn.kepler(2 * np.pi * (t - tp) / period, e)
    x = np.cos(ecc) - e
    y = math.sqrt(1 - e * e) * np.sin(ecc)
    sp, cp = np.sin(psi), np.cos(psi)
    dt = t / 365.25
    a = np.column_stack([sp, cp, f, sp * dt, cp * dt, sp * x, sp * y, cp * x, cp * y])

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
    a = ap.parse_args()
    nss = pd.read_csv(a.nss)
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
        ours = profile_ln_l(t, w, s, psi, f, r.period, r.eccentricity, r.t_periastron - OFFSET, a.dr4_errors)
        theirs = profile_ln_l(t, w, s, psi, f, d.period, e_dr4, d.t_periastron, a.dr4_errors)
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
