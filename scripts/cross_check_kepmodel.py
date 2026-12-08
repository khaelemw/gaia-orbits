"""Cross-check of our maxima with kepmodel (J.-B. Delisle, EUPL-1.2), a
published orbit-fitting package independent of rustellar and gaia-orbits.

Usage (kepmodel's environment):
  data/competitors/venv-kepmodel/Scripts/python.exe -I scripts/cross_check_kepmodel.py TRANSITS_NPZ OUT_CSV

TRANSITS_NPZ from scripts/export_transits.py. For each solution kepmodel's
AstroModel is built on the same transits with the same likelihood: Gaussian,
each transit's error and a free jitter in quadrature (spleaf terms Error and
Jitter), along-scan offsets, parallax, proper motion and one Keplerian in
Thiele-Innes constants (A, B, F, G; delta = A X + F Y, alpha* = B X + G Y,
as kepmodel.tools.design_matrix_ABFG). Its ln L at DR4's published
parameters is first compared with reproduce_nss.py's (the conventions'
check). Then kepmodel's own optimiser (scipy L-BFGS-B, `fit`) maximises
ln L over every parameter and the jitter from two starts: DR4's solution,
and ours (P, e, t_p, with the nine linear parameters from weighted least
squares there, DR4's jitter in the weights).
Eccentricity is bounded to [0, 0.999] (kepmodel's default stops at 0.95).

Reported per solution: kepmodel's ln L at DR4's parameters, its maximum from
each start, and our ln L (gaia-orbits) at our maximum.
"""
import csv
import sys

import numpy as np
from kepmodel import tools
from kepmodel.astro import AstroModel
from spleaf import term

KEP = ["P", "M0", "e", "TIA", "TIB", "TIF", "TIG"]
E_MAX = 0.999


def build(t, w, s, psi, f, jitter, lin, kep):
    m = AstroModel(t, w, np.cos(psi), np.sin(psi), err=term.Error(s), jitter=term.Jitter(max(jitter, 1e-4)))
    dt = t / 365.25
    for name, column, value in zip(("ra", "dec", "plx", "pmra", "pmdec"),
                                   (np.sin(psi), np.cos(psi), f, np.sin(psi) * dt, np.cos(psi) * dt), lin):
        m.add_lin(column, name, value)
    m.add_keplerian(kep, KEP)
    return m


def linear_start(t, w, s, psi, f, jitter, P, M0, e):
    """[ra, dec, plx, pmra, pmdec] and [A, B, F, G] by weighted least squares at (P, M0, e)."""
    dt = t / 365.25
    cols = [np.sin(psi), np.cos(psi), f, np.sin(psi) * dt, np.cos(psi) * dt]
    abfg = tools.design_matrix_ABFG(t, P, e, M0, np.cos(psi), np.sin(psi))
    a = np.column_stack(cols + list(abfg))
    wt = 1 / np.sqrt(s**2 + jitter**2)
    x, *_ = np.linalg.lstsq(a * wt[:, None], w * wt, rcond=None)
    return list(x[:5]), list(x[5:])


def fit(m):
    m.fit_param = [p for p in m.fit_param if not p.startswith("cov.")] + ["cov.jitter.sig"]
    m.fit(bounds={"kep.0.e": (0.0, E_MAX)})
    return m.loglike()


def main():
    path, out = sys.argv[1:3]
    z = np.load(path)
    rows = []
    for sid in z["source_ids"]:
        k = f"s{sid}_"
        data = z[k + "data"]
        t, w, s, psi, f = data[:, np.argsort(data[0])]
        d, ours = z[k + "dr4"], z[k + "ours"]
        row = {"source_id": int(sid), "outcome": str(z[k + "outcome"]), "transits": t.size,
               "ln_l_ours_gaia_orbits": float(ours[3])}
        P, e, tp = d[0], d[1], d[2]
        dr4_kep = [P, -2 * np.pi * tp / P, e, d[3], d[4], d[5], d[6]]
        m = build(t, w, s, psi, f, d[10], [0.0, 0.0, d[7], d[8], d[9]], dr4_kep)
        row["ln_l_kepmodel_at_dr4"] = m.loglike()
        try:
            row["ln_l_kepmodel_from_dr4"] = fit(m)
            row["period_from_dr4"], row["eccentricity_from_dr4"] = m.get_param("kep.0.P"), m.get_param("kep.0.e")
        except Exception as err:  # kepmodel raises a bare Exception when scipy does not converge
            row["ln_l_kepmodel_from_dr4"], row["error_from_dr4"] = float("nan"), str(err)
        P, e, tp = ours[0], min(ours[1], E_MAX), ours[2]
        M0 = -2 * np.pi * tp / P
        lin, abfg = linear_start(t, w, s, psi, f, d[10], P, M0, e)
        m = build(t, w, s, psi, f, d[10], lin, [P, M0, e] + abfg)
        row["ln_l_kepmodel_at_ours_start"] = m.loglike()
        try:
            row["ln_l_kepmodel_from_ours"] = fit(m)
            row["period_from_ours"], row["eccentricity_from_ours"] = m.get_param("kep.0.P"), m.get_param("kep.0.e")
        except Exception as err:
            row["ln_l_kepmodel_from_ours"], row["error_from_ours"] = float("nan"), str(err)
        rows.append(row)
    keys = sorted({x for r in rows for x in r}, key=lambda x: (x != "source_id", x))
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    summarise(rows, out.rsplit(".", 1)[0] + ".md")


def summarise(rows, path, tol=0.01):
    """Counts behind the cross-check, written to `path` and printed."""
    def finite(*v):
        return all(np.isfinite(x) for x in v)
    lines = ["# kepmodel cross-check", "", f"Solutions: {len(rows)}; tolerance {tol} in ln L.", ""]
    conv = [abs(r["ln_l_kepmodel_at_dr4"] - r["ln_l_kepmodel_from_dr4"]) for r in rows
            if finite(r["ln_l_kepmodel_at_dr4"], r.get("ln_l_kepmodel_from_dr4", np.nan))]
    lines.append(f"- kepmodel's ascent from DR4's solution gains more than {tol}: "
                 f"{sum(c > tol for c in conv)} of {len(conv)} (max gain {max(conv):.2e})")
    for outcome in ("same", "higher", "missed"):
        g = [r for r in rows if r["outcome"] == outcome
             and finite(r.get("ln_l_kepmodel_from_ours", np.nan), r.get("ln_l_kepmodel_from_dr4", np.nan))]
        if not g:
            continue
        above = [r["ln_l_kepmodel_from_ours"] - r["ln_l_ours_gaia_orbits"] for r in g]
        best = [max(r["ln_l_kepmodel_from_ours"], r["ln_l_kepmodel_from_dr4"]) - r["ln_l_ours_gaia_orbits"] for r in g]
        lines.append(f"- {outcome} ({len(g)}): kepmodel from our start above our ln L by more than {tol}: "
                     f"{sum(x > tol for x in above)} (max {max(above):.3f}); kepmodel's best of both starts "
                     f"above ours by more than {tol}: {sum(x > tol for x in best)}; below ours by more than {tol}: "
                     f"{sum(x < -tol for x in above)}")
    failed = [r for r in rows if "error_from_dr4" in r or "error_from_ours" in r]
    lines.append(f"- kepmodel fits that did not converge: {len(failed)}")
    open(path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
