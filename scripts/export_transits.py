"""Export the transits and both orbits of chosen OrbitalAlternative solutions
for scripts/cross_check_kepmodel.py (whose environment has no pandas).

Usage:
  python -I scripts/export_transits.py NSS_CSV SOURCES_CSV FITS_CSV[,..] EPOCH_DIR[,..] FLAGS_DIR OUT_NPZ
      [--same N] [--seed S]

SOURCES_CSV is compare_headline.py's per-source output. Exported: every
solution whose outcome is `higher` with our orbit inside the searched range
(not at an edge), every `missed`, and N `same` chosen at random (seed S).
Transits are built exactly as reproduce_nss.py builds them (the data path
that reproduces DR4's published statistics), the perspective term removed.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reproduce_nss as R  # noqa: E402

OFFSET = 7.5 * 365.25  # our t_periastron is days from J2010.0; DR4's from J2017.5


def main():
    ap = argparse.ArgumentParser()
    for name in ("nss", "sources", "fits", "epoch_dir", "flags_dir", "out"):
        ap.add_argument(name)
    ap.add_argument("--same", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    nss = pd.read_csv(a.nss)
    nss = nss[nss.solution_type == "OrbitalAlternative"].drop_duplicates("source_id").set_index("source_id")
    src = pd.read_csv(a.sources)
    fits = pd.concat([pd.read_csv(p) for p in a.fits.split(",")]).drop_duplicates("source_id").set_index("source_id")
    edge = (src.eccentricity_ours > 0.99) | (src.period_ours <= 1.001) | (src.period_ours >= 50_000 * 0.999)
    chosen = pd.concat([
        src[(src.outcome == "higher") & ~edge],
        src[src.outcome == "missed"],
        src[src.outcome == "same"].sample(n=min(a.same, int((src.outcome == "same").sum())), random_state=a.seed),
    ])
    arrays = {}
    ids = []
    for s in chosen.itertuples():
        sid = s.source_id
        d, f = nss.loc[sid], fits.loc[sid]
        ep = next((os.path.join(e, f"{sid}.csv") for e in a.epoch_dir.split(",")
                   if os.path.exists(os.path.join(e, f"{sid}.csv"))), None)
        if ep is None:
            continue
        flags = pd.read_csv(os.path.join(a.flags_dir, f"{sid}.csv"), dtype={"al_ccd_used": str})
        flags = flags[flags.solution_type == "OrbitalAlternative"]
        t, w, sig, psi, fac, _ = R.transits(pd.read_csv(ep), flags, flags.solution_id.iloc[0], d.ra, d.dec, False)
        w = w - R.perspective(d, t, psi, fac)
        k = f"s{sid}_"
        arrays[k + "data"] = np.vstack([t, w, sig, psi, fac])
        # DR4: P, e, tp (from J2017.5), A, B, F, G, plx, pmra, pmdec, jitter.
        arrays[k + "dr4"] = np.array([d.period, d.eccentricity, d.t_periastron, d.a_thiele_innes, d.b_thiele_innes,
                                      d.f_thiele_innes, d.g_thiele_innes, d.parallax, d.pmra, d.pmdec,
                                      d.astrometric_jitter])
        # Ours: P, e, tp (from J2017.5), and our ln L at our maximum.
        arrays[k + "ours"] = np.array([f.period, f.eccentricity, f.t_periastron - OFFSET, f.ln_l_keplerian])
        arrays[k + "outcome"] = np.array(s.outcome)
        ids.append(sid)
    arrays["source_ids"] = np.array(ids, dtype=np.int64)
    np.savez(a.out, **arrays)
    print(f"{len(ids)} solutions to {a.out}: {chosen.outcome.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
