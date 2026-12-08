"""DR4 NSS masses for every exoplanet candidate.

Usage:
  python -I -u scripts/fetch_masses.py OUT_CSV

Every column of gaiadr4.nss_masses and gaiadr4.nss_masses_supp (a `table`
column says which) for the sources of gaiadr4.gaia_exoplanet_candidates.
Set GAIA_CREDENTIALS to sign in, as in sample.py.
"""
import csv
import os
import sys

import numpy as np
from astroquery.gaia import Gaia


def main():
    out = sys.argv[1]
    path = os.environ.get("GAIA_CREDENTIALS")
    if path:
        Gaia.login(credentials_file=path)
    rows, header = [], None
    for name in ("nss_masses", "nss_masses_supp"):
        table = f"gaiadr4.{name}"
        columns = [c.name for c in Gaia.load_table(table).columns]
        query = (f"SELECT {', '.join('m.' + c for c in columns)} FROM {table} AS m "
                 "JOIN gaiadr4.gaia_exoplanet_candidates AS c ON c.source_id = m.source_id")
        result = Gaia.launch_job_async(query).get_results()
        if header is None:
            header = list(result.colnames)
        for row in result:
            cells = {}
            for c in result.colnames:
                v = row[c]
                if v is np.ma.masked:
                    cells[c] = ""
                elif isinstance(v, bytes):
                    cells[c] = v.decode()
                elif isinstance(v, (float, np.floating)):
                    cells[c] = repr(float(v))
                elif getattr(v, "ndim", 0) > 0:
                    cells[c] = " ".join(repr(float(x)) for x in np.ravel(v))
                else:
                    cells[c] = str(v)
            cells["table"] = name
            rows.append(cells)
        print(f"{name}: {len(result)} rows")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header + ["table"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
