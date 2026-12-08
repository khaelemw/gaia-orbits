"""Reproduce DR4's published orbit statistics from its own parameters.

An implementation independent of rustellar and gaia-orbits (numpy only), for
the reproduction gate: take each published DR4 orbital solution exactly as
given, evaluate it on the epoch astrometry that solution used (its own NSS
epoch flags), and compare the chi^2 and BIC with the published
`obj_func_value` and `bic`.

Definitions, all from the Gaia DR4 documentation (Chapter 11 and the data
model) and Sahlmann et al. (2026):

- binning (11.1.3.1, AstroTransitWeightedMean): per transit the weighted mean
  of the used CCDs, weights 1/sigma^2, error W^-1/2, weighted mean time;
- time: barycentric, obs_time_tcb + obs_time_bary_corr (epoch-astrometry data
  model), counted from J2017.5 (the DR4 reference epoch), Julian years of
  365.25 d for the motion;
- model (11.2.4.3, eq. 11.9): along-scan offsets, parallax, proper motion and
  the photocentre orbit in Campbell elements; t_periastron counted from the
  reference epoch;
- the jitter added in quadrature to each transit error (11.2.4.3.1, eq. 15);
- ln L and BIC (Sahlmann et al. 2026, eqs. 17-20), k = 13 for a Keplerian.

Each solution is also evaluated with one definition changed at a time (time
at Gaia, no TUWE rescaling, no or reversed perspective term, Campbell instead
of Thiele-Innes elements, no acceleration/jerk offsets) to show which the
published values need.

Usage: python -I reproduce_nss.py NSS_CSV[,NSS_CSV...] EPOCH_DIR[,EPOCH_DIR...] FLAGS_DIR OUT_CSV
       [--limit N] [--types T1,T2,...]
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

MAS_PER_RAD = 180.0 / math.pi * 3.6e6
NS_PER_DAY = 86400e9
J2017_5_FROM_J2010 = 7.5 * 365.25  # days
AU_KM_S_YR = 4.740470446  # km/s per (au/yr)


def tangent_plane(ra, dec, ra0, dec0):
    """Gnomonic (xi, eta) of (ra, dec) about (ra0, dec0), degrees in, mas out."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    da = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(da)
    xi = np.cos(dec) * np.sin(da) / cos_c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(da)) / cos_c
    return xi * MAS_PER_RAD, eta * MAS_PER_RAD


def kepler(m, e):
    """Eccentric anomaly for mean anomaly m (radians), Newton to 1e-15."""
    m = np.mod(m, 2 * np.pi)
    big = e > 0.8
    ecc = np.where(big, np.pi, m) if np.ndim(m) else (np.pi if big else m)
    ecc = np.asarray(ecc, dtype=float)
    for _ in range(100):
        f = ecc - e * np.sin(ecc) - m
        step = f / (1 - e * np.cos(ecc))
        ecc = ecc - step
        if np.max(np.abs(step)) < 1e-15:
            break
    return ecc


def transits(epoch, flags, sol, ra, dec, gaia_time):
    """Per-transit (t [d from J2017.5], w about (ra, dec) [mas], sigma, psi, f_w)."""
    fl = flags[flags.solution_id == sol]
    use = {}
    for t, al, ccd in zip(fl.transit_id, fl.al_used, fl.al_ccd_used.astype(str)):
        if int(al) == 1 and len(ccd) == 10:
            use[int(t)] = ccd
    rows = []
    e = epoch.dropna(subset=["centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle", "parallax_factor_al"])
    keep = [
        int(t) in use and use[int(t)][int(c)] == "1"
        for t, c in zip(e.transit_id, e.ccd)
    ]
    e = e[np.array(keep, dtype=bool)]
    xi, eta = tangent_plane(e.ra0.to_numpy(), e.dec0.to_numpy(), ra, dec)
    psi = np.radians(e.scan_pos_angle.to_numpy())
    w = e.centroid_pos_al.to_numpy() + xi * np.sin(psi) + eta * np.cos(psi)
    t = e.obs_time_tcb.to_numpy(dtype=np.int64).astype(float) / NS_PER_DAY
    if not gaia_time:
        t = t + e.obs_time_bary_corr.to_numpy() / NS_PER_DAY
    t = t - J2017_5_FROM_J2010
    s = e.centroid_pos_error_al.to_numpy()
    df = pd.DataFrame({"id": e.transit_id.to_numpy(), "t": t, "w": w, "s": s, "psi": psi,
                       "f": e.parallax_factor_al.to_numpy()})
    df["wt"] = 1 / df.s**2
    for col in ("t", "w"):
        df[col + "x"] = df[col] * df.wt
    df["sn"] = np.sin(df.psi) * df.wt
    df["cs"] = np.cos(df.psi) * df.wt
    df["fx"] = df.f * df.wt
    g = df.groupby("id", sort=False).agg(wt=("wt", "sum"), tx=("tx", "sum"), wx=("wx", "sum"),
                                          sn=("sn", "sum"), cs=("cs", "sum"), fx=("fx", "sum"),
                                          n=("wt", "size"))
    return (g.tx / g.wt).to_numpy(), (g.wx / g.wt).to_numpy(), (1 / np.sqrt(g.wt)).to_numpy(), \
        np.arctan2(g.sn, g.cs).to_numpy(), (g.fx / g.wt).to_numpy(), int(g.n.sum())


def value(r, name):
    """A column of the solution row, NaN if the table has no such column."""
    v = getattr(r, name, float("nan"))
    return float("nan") if v is None or (isinstance(v, str) and not v) else float(v)


def keplerian(t, period, tp, e, thiele_innes=None, campbell=None):
    """(d alpha*, d delta) of one photocentre orbit, mas.

    Thiele-Innes (A, B, F, G): d alpha* = B X + G Y, d delta = A X + F Y with
    X = cos E - e, Y = sqrt(1 - e^2) sin E. Campbell (a0, omega, Omega, i), as
    eq. 11.9 of the DR4 documentation.
    """
    m = 2 * np.pi * (t - tp) / period
    ecc = kepler(m, e)
    if thiele_innes is not None:
        a, b, f, g = thiele_innes
        x = np.cos(ecc) - e
        y = math.sqrt(1 - e * e) * np.sin(ecc)
        return b * x + g * y, a * x + f * y
    a0, om, big_om, inc = campbell
    nu = 2 * np.arctan2(math.sqrt(1 + e) * np.sin(ecc / 2), math.sqrt(1 - e) * np.cos(ecc / 2))
    rad = a0 * (1 - e * np.cos(ecc))
    u = nu + om
    x = rad * (np.cos(u) * math.sin(big_om) + np.sin(u) * math.cos(big_om) * math.cos(inc))
    y = rad * (np.cos(u) * math.cos(big_om) - np.sin(u) * math.sin(big_om) * math.cos(inc))
    return x, y


# Sahlmann et al. (2026) eqs. 2-3: offsets that decorrelate the acceleration
# and jerk terms, Julian years.
T_A, T_B = 1.5, 2.0


def model(r, t, psi, f, form="published", offsets=True):
    """The along-scan model at the published parameters (offsets zero about (ra, dec)).

    `form` picks the orbit's parameters: "published" uses Thiele-Innes where
    the solution gives them and else Campbell elements; "campbell" forces
    Campbell elements.
    """
    dt = t / 365.25
    sp, cp = np.sin(psi), np.cos(psi)
    w = r.parallax * f + (r.pmra * sp + r.pmdec * cp) * dt
    acc_ra, acc_dec = value(r, "acceleration_ra"), value(r, "acceleration_dec")
    if not np.isnan(acc_ra):
        ta = T_A if offsets else 0.0
        w = w + 0.5 * (dt**2 - ta**2) * (acc_ra * sp + acc_dec * cp)
    jerk_ra, jerk_dec = value(r, "derivative_acceleration_ra"), value(r, "derivative_acceleration_dec")
    if not np.isnan(jerk_ra):
        tb = T_B if offsets else 0.0
        w = w + (dt**2 - tb**2) * dt / 6 * (jerk_ra * sp + jerk_dec * cp)
    for k in ("", "2"):
        period = value(r, "period" + k)
        if np.isnan(period):
            continue
        e = value(r, "eccentricity" + k)
        e = 0.0 if np.isnan(e) else e
        ti = [value(r, f"{c}_thiele_innes{k}") for c in "abfg"]
        if form == "published" and not any(np.isnan(ti)):
            x, y = keplerian(t, period, value(r, "t_periastron" + k), e, thiele_innes=ti)
        else:
            om = value(r, "arg_periastron" + k)
            om = 0.0 if np.isnan(om) else math.radians(om)
            x, y = keplerian(t, period, value(r, "t_periastron" + k), e, campbell=(
                value(r, "semi_major_axis" + k), om,
                math.radians(value(r, "pos_ascending_node" + k)), math.radians(value(r, "inclination" + k))))
        w = w + sp * x + cp * y
    return w


def perspective(r, t, psi, f):
    """First-order perspective acceleration on w (11.1.3.3): -mu_r t (plx f_w + t mu.psi)."""
    rv = value(r, "rv_used_in_astrometry")
    if np.isnan(rv):
        return np.zeros_like(t)
    mu_r = rv * r.parallax / AU_KM_S_YR / MAS_PER_RAD  # 1/yr
    dt = t / 365.25
    return -mu_r * dt * (r.parallax * f + dt * (r.pmra * np.sin(psi) + r.pmdec * np.cos(psi)))


def gof_of(chi2, nu):
    """The Wilson-Hilferty gaussianised goodness of fit of chi^2 with nu dof."""
    return math.sqrt(4.5 * nu) * ((chi2 / nu) ** (1 / 3) + 2 / (9 * nu) - 1)


def fitted(bit_index):
    """Model parameters fitted, from bit_index (leading bit and jitter excluded)."""
    return bin(int(bit_index)).count("1") - 1


# The exoplanet pipeline's models and their parameter counts with the jitter
# (Sahlmann et al. 2026, Table 1).
EXOPLANET_K = {"OrbitalAlternative": 13, "OrbitalAlternativeAcceleration": 15,
               "OrbitalAlternativeJerk": 17, "OrbitalAlternativeMultiple": 20}

TYPES = ("Orbital,OrbitalPoorlyConstrained,OrbitalAlternative,OrbitalAlternativeAcceleration,"
         "OrbitalAlternativeJerk,OrbitalAlternativeMultiple")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nss", help="NSS solution CSVs, comma-separated")
    ap.add_argument("epoch_dir", help="epoch-astrometry directories, comma-separated")
    ap.add_argument("flags_dir")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--types", default=TYPES)
    ap.add_argument("--rv-from", help="CSVs, comma-separated, whose rv_used_in_astrometry (an NSS table) or "
                    "radial_velocity (gaia_source) fill in a source's radial velocity where its solution's "
                    "table has none (nss_multiple_orbits)")
    a = ap.parse_args()
    tables, without_rv = [], set()
    for path in a.nss.split(","):
        t = pd.read_csv(path)
        t["table"] = os.path.splitext(os.path.basename(path))[0]
        if "rv_used_in_astrometry" not in t.columns:
            without_rv.add(t["table"].iloc[0])
        tables.append(t)
    nss = pd.concat(tables, ignore_index=True)
    nss = nss[nss.solution_type.isin(a.types.split(","))]
    # A source listed twice among the candidates appears twice in the join.
    nss = nss.drop_duplicates(["source_id", "solution_id", "solution_type", "table"])
    if a.rv_from:
        # In order: each CSV's rv_used_in_astrometry (another NSS table) or
        # radial_velocity (gaia_source) fills the sources still without one,
        # only for tables that give no radial velocity (nss_multiple_orbits).
        # A solution of nss_two_body_orbit with rv_used_in_astrometry empty
        # used none, and its published statistics are reproduced without the
        # perspective term.
        if "rv_used_in_astrometry" not in nss.columns:
            nss["rv_used_in_astrometry"] = np.nan
        nss["rv_source"] = np.where(nss.rv_used_in_astrometry.notna(), "own table", "")
        for path in a.rv_from.split(","):
            other = pd.read_csv(path)
            col = "rv_used_in_astrometry" if "rv_used_in_astrometry" in other.columns else "radial_velocity"
            rv = other.dropna(subset=[col]).drop_duplicates("source_id").set_index("source_id")[col]
            missing = nss.rv_used_in_astrometry.isna() & nss.table.isin(without_rv)
            filled = nss.loc[missing, "source_id"].map(rv)
            nss.loc[missing, "rv_used_in_astrometry"] = filled
            nss.loc[missing & nss.rv_used_in_astrometry.notna(), "rv_source"] = os.path.basename(path)
    out = []
    for i, r in enumerate(nss.itertuples()):
        if a.limit and i >= a.limit:
            break
        ep = next((os.path.join(e, f"{r.source_id}.csv") for e in a.epoch_dir.split(",")
                   if os.path.exists(os.path.join(e, f"{r.source_id}.csv"))), "")
        fp = os.path.join(a.flags_dir, f"{r.source_id}.csv")
        exoplanet = r.solution_type in EXOPLANET_K
        rescaled = getattr(r, "tuwe_uncertainty_rescaled", False) in (True, "True", "true", 1)
        jitter = value(r, "astrometric_jitter")
        row = {"source_id": r.source_id, "table": r.table, "solution_type": r.solution_type,
               "pipeline": "exoplanet" if exoplanet else "binary",
               "bit_index": r.bit_index, "n_good_obs_al": r.astrometric_n_good_obs_al,
               "obj_func_value": value(r, "obj_func_value"), "bic": r.bic, "gof": value(r, "gof"),
               "jitter": jitter, "tuwe_rescaled": rescaled, "tuwe": value(r, "tuwe"),
               "rv": value(r, "rv_used_in_astrometry"), "rv_used": getattr(r, "rv_used", None),
               "rv_source": getattr(r, "rv_source", ""),
               "parallax": r.parallax, "status": "ok"}
        if not ep:
            row["status"] = "no epoch file"
            out.append(row)
            continue
        if not os.path.exists(fp):
            row["status"] = "no flags file"
            out.append(row)
            continue
        flags = pd.read_csv(fp, dtype={"al_ccd_used": str})
        # solution_id names a processing run, not a solution: every solution
        # of nss_two_body_orbit shares one, nss_multiple_orbits has another,
        # and the flags carry their own. A source's solutions are told apart
        # by their type.
        flags = flags[flags.solution_type == r.solution_type]
        if flags.empty:
            row["status"] = "no flags for this solution"
            out.append(row)
            continue
        epoch = pd.read_csv(ep)
        k = EXOPLANET_K[r.solution_type] if exoplanet else fitted(r.bit_index)
        cache = {}

        def chi2s(gaia_time=False, tuwe=True, persp=1.0, form="published", offsets=True):
            if gaia_time not in cache:
                cache[gaia_time] = transits(epoch, flags, flags.solution_id.iloc[0], r.ra, r.dec, gaia_time)
            t, w, s, psi, f, nccd = cache[gaia_time]
            if rescaled and tuwe:
                s = s * r.tuwe
            res = w - model(r, t, psi, f, form, offsets) - persp * perspective(r, t, psi, f)
            var = s**2 + jitter**2
            return (float(np.sum(res**2 / s**2)), float(np.sum(res**2 / var)),
                    float(np.sum(np.log(2 * np.pi * var))), len(t), nccd)

        chi2, chi2_jit, log_var, n, nccd = chi2s()
        ln_n = math.log(n)
        m2lnl = chi2_jit + log_var
        # The published bic, as reproduced. Binary pipeline (Orbital,
        # OrbitalPoorlyConstrained): chi^2 on the errors alone, the
        # normalisation with the jitter, the k model parameters of bit_index.
        # Exoplanet pipeline: -2 ln L with the jitter in both terms, k of its
        # Table 1 (Sahlmann et al. 2026 eqs. 17-20).
        bic_repro = m2lnl + k * ln_n if exoplanet else chi2 + log_var + k * ln_n

        def bic_of(c):
            return (c[1] + c[2] + k * ln_n) if exoplanet else (c[0] + c[2] + k * ln_n)

        row.update({
            "transits": n, "ccds": nccd, "k": k,
            "chi2": chi2, "chi2_jit": chi2_jit, "log_var": log_var, "m2lnl_jit": m2lnl,
            "bic_repro": bic_repro,
            "gof_repro": gof_of(chi2, n - k),
            # One definition changed at a time: the bic it would give.
            "bic_gaia_time": bic_of(chi2s(gaia_time=True)),
            "bic_no_tuwe": bic_of(chi2s(tuwe=False)) if rescaled else bic_repro,
            "bic_no_perspective": bic_of(chi2s(persp=0.0)),
            "bic_perspective_flipped": bic_of(chi2s(persp=-1.0)),
            "bic_campbell": bic_of(chi2s(form="campbell")),
            "bic_no_offsets": bic_of(chi2s(offsets=False)),
        })
        out.append(row)
    d = pd.DataFrame(out)
    d.to_csv(a.out, index=False)
    ok = d[d.status == "ok"].copy()
    print(len(d), "solutions,", len(ok), "evaluated;", d.status.value_counts().to_dict())
    if ok.empty:
        return
    ok["dbic"] = (ok.bic_repro - ok.bic).abs()
    for t, g in ok.groupby("solution_type"):
        q = g.dbic.quantile([0.5, 0.99]).to_list()
        print(f"{t}: {len(g)}, |bic_repro - bic| median {q[0]:.2e}, 99% {q[1]:.2e}, max {g.dbic.max():.2e}, "
              f"ccds == n_good {int((g.ccds == g.n_good_obs_al).sum())}")
    b = ok[ok.pipeline == "binary"]
    if len(b):
        print("binary |chi2/obj_func_value - 1| max", (b.chi2 / b.obj_func_value - 1).abs().max(),
              "|gof_repro - gof| max", (b.gof_repro - b.gof).abs().max())


if __name__ == "__main__":
    sys.exit(main())
