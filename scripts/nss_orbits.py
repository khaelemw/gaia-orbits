"""DR4 orbital solutions and gaia_source astrometry for given sources.

Usage:
  python -I -u scripts/nss_orbits.py IDS_CSV OUT_CSV
  python -I -u scripts/nss_orbits.py --candidates OUT_CSV [--table NAME]

IDS_CSV has a `source_id` column; --candidates takes every source of
gaiadr4.gaia_exoplanet_candidates instead. Writes every nss_two_body_orbit column
(a source can have more than one solution) and the gaia_source position,
reference epoch and magnitude. --table reads another table with the same
layout (nss_two_body_orbit_supp, nss_multiple_orbits, nss_multiple_orbits_supp). Set GAIA_CREDENTIALS to sign in, as in
sample.py.
"""
import csv
import json
import os
import sys

import numpy as np

from astroquery.gaia import Gaia


def main():
    ids_csv, out = sys.argv[1], sys.argv[2]
    path = os.environ.get("GAIA_CREDENTIALS")
    if path:
        Gaia.login(credentials_file=path)
    candidates = ids_csv == "--candidates"
    rest = sys.argv[3:]
    table_name = "gaiadr4." + (rest[rest.index("--table") + 1] if "--table" in rest else "nss_two_body_orbit")
    if candidates:
        ids = []
    else:
        with open(ids_csv, newline="") as fh:
            ids = [int(r["source_id"]) for r in csv.DictReader(fh)]
    # astropy cannot parse original_solution_types ("50x" char size), so list the rest.
    columns = [c.name for c in Gaia.load_table(table_name).columns
               if c.name != "original_solution_types"]
    query = f"""
SELECT {", ".join("o." + c for c in columns)}, g.ref_epoch AS gaia_ref_epoch, g.ra AS gaia_ra, g.dec AS gaia_dec,
  g.parallax AS gaia_parallax, g.phot_g_mean_mag, g.ruwe
FROM {table_name} AS o
JOIN gaiadr4.gaia_source AS g ON g.source_id = o.source_id
"""
    if candidates:
        query += " JOIN gaiadr4.gaia_exoplanet_candidates AS c ON c.source_id = o.source_id"
    else:
        query += f" WHERE o.source_id IN ({', '.join(str(i) for i in ids)})"
    table = Gaia.launch_job_async(query).get_results()
    # Array columns (corr_vec) as JSON lists, so the CSV keeps one row per solution.
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(table.colnames)
        for row in table:
            cells = []
            for name in table.colnames:
                v = row[name]
                if getattr(v, "ndim", 0) > 0:
                    cells.append(json.dumps([None if x is np.ma.masked else float(x) for x in v]))
                elif v is np.ma.masked:
                    cells.append("")
                elif isinstance(v, (float, np.floating)):
                    cells.append(repr(float(v)))
                elif isinstance(v, bytes):
                    cells.append(v.decode())
                else:
                    cells.append(str(v))
            w.writerow(cells)
    print(f"{len(table)} solutions for {len(set(table['source_id']))} sources to {out}")


if __name__ == "__main__":
    main()
