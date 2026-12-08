"""Which objective each DR4 pipeline's published solution is a stationary point of.

usage: python -I scripts/stationarity.py REPRODUCE_INPUT_ARGS... OUT_CSV
       (same inputs as reproduce_nss.py: NSS_CSV[,..] EPOCH_DIR[,..] FLAGS_DIR,
       then the output path; --limit N, --types T1,T2)

A maximum-likelihood solution makes the likelihood stationary in every
fitted parameter. The model is linear in nine of them at fixed (P, e, tp):
the two offsets, parallax, two proper motions and the four Thiele-Innes
constants (which span the Campbell a, i, omega, Omega), plus the
acceleration and jerk terms where fitted. So at the published (P, e, tp) the
Gauss-Newton step from the published linear parameters,
delta = (J^T W J)^-1 J^T W r, vanishes for the weights W the pipeline used,
and is reported here in units of each parameter's formal error,
z = delta / sqrt(diag (J^T W J)^-1). Two weightings are tested:

- errors alone, W = 1 / sigma^2 (sigma x TUWE where the solution is flagged
  tuwe_uncertainty_rescaled);
- errors and the published jitter s in quadrature, W = 1 / (sigma^2 + s^2).

The published jitter is also compared with the maximum-likelihood jitter of
the published residuals (the s that maximises
-1/2 sum[r^2 / (sigma^2 + s^2) + ln(sigma^2 + s^2)]), and with the rule
that sets chi^2 with s in quadrature to its median: the Wilson-Hilferty
goodness of fit (Wilson & Hilferty 1931; DR4's `gof`) of that chi^2 with
n - k degrees of freedom, zero where the rule holds, is reported, and for
s = 0 the published gof (of chi^2 without a jitter), which the rule leaves
at or below zero.

Solutions with fewer orbital parameters than the full seven (bit_index with a
fixed eccentricity, k = 10) are skipped: the four Thiele-Innes directions are
then not all free.
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reproduce_nss as R  # noqa: E402


def design(r, t, psi, f):
    dt = t / 365.25
    sp, cp = np.sin(psi), np.cos(psi)
    cols = [sp, cp, f, sp * dt, cp * dt]
    if not np.isnan(R.value(r, "acceleration_ra")):
        q = 0.5 * (dt**2 - R.T_A**2)
        cols += [sp * q, cp * q]
    if not np.isnan(R.value(r, "derivative_acceleration_ra")):
        q = (dt**2 - R.T_B**2) * dt / 6
        cols += [sp * q, cp * q]
    for k in ("", "2"):
        period = R.value(r, "period" + k)
        if np.isnan(period):
            continue
        e = R.value(r, "eccentricity" + k)
        e = 0.0 if np.isnan(e) else e
        ecc = R.kepler(2 * np.pi * (t - R.value(r, "t_periastron" + k)) / period, e)
        x = np.cos(ecc) - e
        y = math.sqrt(1 - e * e) * np.sin(ecc)
        cols += [sp * x, sp * y, cp * x, cp * y]
    return np.column_stack(cols)


def step_z(j, res, var):
    w = 1 / var
    a = j.T @ (j * w[:, None])
    cov = np.linalg.inv(a)
    delta = cov @ (j.T @ (w * res))
    return float(np.max(np.abs(delta / np.sqrt(np.diag(cov)))))


def ml_jitter(res, s):
    def nll(x):
        v = s**2 + x * x
        return 0.5 * np.sum(res**2 / v + np.log(v))
    hi = max(10 * float(np.std(res)), 1e-3)
    best = minimize_scalar(nll, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-9})
    return float(best.x) if nll(best.x) < nll(0.0) else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nss")
    p.add_argument("epoch_dir")
    p.add_argument("flags_dir")
    p.add_argument("out")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--types", default=R.TYPES)
    a = p.parse_args()
    nss = pd.concat([pd.read_csv(x).assign(table=os.path.basename(x)) for x in a.nss.split(",")], ignore_index=True)
    nss = nss[nss.solution_type.isin(a.types.split(","))]
    # A source listed twice among the candidates appears twice in the join.
    nss = nss.drop_duplicates(["source_id", "solution_id", "solution_type", "table"])
    out = []
    for i, r in enumerate(nss.itertuples()):
        if a.limit and i >= a.limit:
            break
        ep = next((os.path.join(e, f"{r.source_id}.csv") for e in a.epoch_dir.split(",")
                   if os.path.exists(os.path.join(e, f"{r.source_id}.csv"))), "")
        fp = os.path.join(a.flags_dir, f"{r.source_id}.csv")
        if not ep or not os.path.exists(fp):
            continue
        exoplanet = r.solution_type in R.EXOPLANET_K
        if not exoplanet and R.fitted(r.bit_index) < 12:
            continue
        flags = pd.read_csv(fp, dtype={"al_ccd_used": str})
        flags = flags[flags.solution_type == r.solution_type]
        if flags.empty:
            continue
        t, w, s, psi, f, _ = R.transits(pd.read_csv(ep), flags, flags.solution_id.iloc[0], r.ra, r.dec, False)
        if getattr(r, "tuwe_uncertainty_rescaled", False) in (True, "True", "true", 1):
            s = s * r.tuwe
        jit = R.value(r, "astrometric_jitter")
        jit = 0.0 if np.isnan(jit) else jit
        res = w - R.model(r, t, psi, f) - R.perspective(r, t, psi, f)
        j = design(r, t, psi, f)
        k = R.EXOPLANET_K[r.solution_type] if exoplanet else R.fitted(r.bit_index)
        chi2_jit = float(np.sum(res**2 / (s**2 + jit**2)))
        out.append({
            "source_id": r.source_id, "solution_type": r.solution_type,
            "pipeline": "exoplanet" if exoplanet else "binary", "transits": len(t),
            "jitter": jit, "jitter_ml_at_published": ml_jitter(res, s),
            "z_errors_only": step_z(j, res, s**2), "z_with_jitter": step_z(j, res, s**2 + jit**2),
            "k": k, "gof_published": R.value(r, "gof"), "gof_chi2_with_jitter": R.gof_of(chi2_jit, len(t) - k),
        })
    d = pd.DataFrame(out)
    d.to_csv(a.out, index=False)
    for (pipe, typ), g in d.groupby(["pipeline", "solution_type"]):
        jz = g[g.jitter > 0]
        print(f"{pipe} {typ}: {len(g)} solutions ({len(jz)} with jitter > 0)")
        for c in ("z_errors_only", "z_with_jitter"):
            q = jz[c].quantile([0.5, 0.9, 0.99]).to_list() if len(jz) else [float('nan')] * 3
            print(f"  {c} (jitter > 0): median {q[0]:.2e}, 90% {q[1]:.2e}, 99% {q[2]:.2e}")
        dj = (jz.jitter_ml_at_published - jz.jitter).abs()
        if len(jz):
            print(f"  |ML jitter at published - published| median {dj.median():.2e}, 99% {dj.quantile(0.99):.2e} mas")
            f = jz.gof_chi2_with_jitter.abs()
            print(f"  jitter > 0: |Wilson-Hilferty gof of chi^2 with the jitter| < 0.002 for {(f < 0.002).sum()} "
                  f"of {len(jz)} ({(f < 0.002).mean():.2%}); median {f.median():.2e}, max {f.max():.2e}")
        z0 = g[g.jitter == 0]
        if len(z0) and pipe == "binary":
            print(f"  jitter = 0: published gof <= 0 for {(z0.gof_published <= 1e-9).sum()} of {len(z0)}")


if __name__ == "__main__":
    main()
