"""The candidate lists and the radial velocities for multiple orbits.

Usage:
  python -I -u scripts/fetch_reference.py OUT_DIR

Writes, from the Gaia DR4 archive:
- dr4_exoplanet_candidates.csv: every row of gaiadr4.gaia_exoplanet_candidates
  (source_id, gaia_candidate_id, origin, solution_type) with gaia_source's
  phot_g_mean_mag; a source can have more than one candidate row;
- dr4_exoplanet_candidates_faint.csv: the source_ids with G >= 16, outside
  the epoch-astrometry golden sample, fetched through DataLink;
- dr4_multiple_orbits_rv.csv: gaia_source radial_velocity and its error for
  the candidates with an nss_multiple_orbits solution and no
  rv_used_in_astrometry in nss_two_body_orbit (nss_multiple_orbits gives
  none); needs OUT_DIR/dr4_candidates_nss_full.csv and
  OUT_DIR/dr4_candidates_nss_multiple_orbits.csv (scripts/nss_orbits.py).

Set GAIA_CREDENTIALS to sign in, as in sample.py.
"""
import csv
import os
import sys

import numpy as np
from astroquery.gaia import Gaia


def write(table, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(table.colnames)
        for row in table:
            cells = []
            for c in table.colnames:
                v = row[c]
                if v is np.ma.masked:
                    cells.append("")
                elif isinstance(v, bytes):
                    cells.append(v.decode())
                else:
                    cells.append(str(v))
            w.writerow(cells)
    print(f"{len(table)} rows to {path}")


def main():
    out = sys.argv[1]
    path = os.environ.get("GAIA_CREDENTIALS")
    if path:
        Gaia.login(credentials_file=path)
    cands = Gaia.launch_job_async(
        "SELECT c.source_id, c.gaia_candidate_id, c.origin, c.solution_type, g.phot_g_mean_mag "
        "FROM gaiadr4.gaia_exoplanet_candidates AS c JOIN gaiadr4.gaia_source AS g ON g.source_id = c.source_id"
    ).get_results()
    write(cands, os.path.join(out, "dr4_exoplanet_candidates.csv"))
    faint = sorted({int(r["source_id"]) for r in cands if r["phot_g_mean_mag"] is not np.ma.masked
                    and float(r["phot_g_mean_mag"]) >= 16})
    with open(os.path.join(out, "dr4_exoplanet_candidates_faint.csv"), "w", newline="") as fh:
        fh.write("source_id\n" + "".join(f"{s}\n" for s in faint))
    print(f"{len(faint)} faint sources")

    with_rv = set()
    with open(os.path.join(out, "dr4_candidates_nss_full.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("rv_used_in_astrometry"):
                with_rv.add(int(r["source_id"]))
    with open(os.path.join(out, "dr4_candidates_nss_multiple_orbits.csv"), newline="") as fh:
        ids = sorted({int(r["source_id"]) for r in csv.DictReader(fh)} - with_rv)
    rv = Gaia.launch_job_async(
        "SELECT source_id, radial_velocity, radial_velocity_error FROM gaiadr4.gaia_source "
        f"WHERE source_id IN ({', '.join(map(str, ids))})"
    ).get_results()
    write(rv, os.path.join(out, "dr4_multiple_orbits_rv.csv"))


if __name__ == "__main__":
    main()
