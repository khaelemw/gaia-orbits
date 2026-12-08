"""Fetch Gaia DR4 epoch astrometry per source through DataLink.

Usage:
  python -I -u scripts/fetch_epoch_astrometry.py IDS_CSV OUT_DIR [--batch N] [--pause S]

IDS_CSV has a `source_id` column (the sample files from sample.py do).
Each source is written to OUT_DIR/<source_id>.csv, one row per CCD
observation, in the same columns and format as fetch_golden.py (and the
Rust fetcher): the transit's scalar columns repeated, `ccd` (0 for SM, 1 to
9 for AF1 to AF9), then each per-CCD array's element for that CCD. The
archive sends `solution_id`, `source_id`, `ra0` and `dec0` as table
parameters; they are put back as columns. It asks for the
`DATAMODEL_STANDARD` structure (`INDIVIDUAL` is refused since 2026-12). Sources the archive has no epoch astrometry for
are listed in OUT_DIR/missing.txt.

Rerunning skips sources already written or listed as missing, so it
resumes. Requests go in batches, with a pause between them and backoff
when the archive is busy.
Set GAIA_CREDENTIALS to a file holding your archive user name and password
(two lines) to run signed in, with a signed-in user's quotas.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from astroquery.gaia import Gaia

RELEASE = "Gaia DR4"
RETRIEVAL = "EPOCH_ASTROMETRY"


def sign_in():
    """Sign in if GAIA_CREDENTIALS names a file of two lines, user then password."""
    path = os.environ.get("GAIA_CREDENTIALS")
    if path:
        Gaia.login(credentials_file=path)
        print("signed in to the Gaia archive", flush=True)


def cell(value):
    """A CSV cell, as fetch_golden.py writes it: empty for masked or NaN,
    exact repr for floats (a float32 widened exactly), 1 or 0 for booleans."""
    if value is None or value is np.ma.masked:
        return ""
    if isinstance(value, (np.bool_, bool)):
        return "1" if value else "0"
    if isinstance(value, (np.floating, float)):
        return "" if np.isnan(value) else repr(float(value))
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.integer):
        return str(int(value))
    return str(value)


# The archive sends these per-source values as table parameters; the golden
# sample has them as columns, in this order around the transit columns.
LEADING = ["solution_id", "source_id"]
AFTER_TRANSIT = ["ra0", "dec0"]


def flatten(element):
    """Rows per CCD from one source's VOTable (one row per transit), with the
    columns and cells of fetch_golden.py: the parameters above put back as
    columns, scalars, `ccd`, then the per-CCD arrays."""
    params = {p.name: p.value for p in element.params}
    data = element.array
    fields = [f.name for f in element.fields]
    lists = [f.name for f in element.fields if f.arraysize and f.datatype != "char"]
    order = []
    for name in fields:
        if name == "transit_id":
            order += LEADING + ["transit_id"] + AFTER_TRANSIT
        else:
            order.append(name)
    scalars = [n for n in order if n not in lists]
    header = scalars + ["ccd"] + lists
    rows = []
    for i in range(len(data)):
        values = {}
        for n in lists:
            v = data[n][i]
            null = v is np.ma.masked or bool(np.ma.getmaskarray(data[n])[i])
            values[n] = None if null else v
        width = max((len(v) for v in values.values() if v is not None), default=1)
        head = [cell(params[n] if n in params and n not in fields else data[n][i]) for n in scalars]
        for k in range(width):
            rows.append(
                head
                + [str(k)]
                + [cell(values[n][k]) if values[n] is not None and k < len(values[n]) else "" for n in lists]
            )
    return int(params["source_id"]), header, rows


def write(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def fetch(ids, pause):
    """The archive's tables for `ids`, by source_id, retrying while busy."""
    for attempt in range(8):
        try:
            products = Gaia.load_data(
                ids=ids,
                data_release=RELEASE,
                retrieval_type=RETRIEVAL,
                data_structure="DATAMODEL_STANDARD",
                format="votable",
            )
            break
        except Exception as e:  # the archive answers 503 when overloaded
            wait = pause * 2**attempt
            print(f"  busy or failed ({type(e).__name__}: {str(e)[:120]}); retry in {wait:.0f} s", flush=True)
            time.sleep(wait)
    else:
        raise RuntimeError("the archive kept refusing; rerun later to resume")
    found = {}
    for elements in products.values():
        for element in elements:
            if len(element.array) == 0:
                continue
            source, header, rows = flatten(element)
            found[source] = (header, rows)
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids_csv")
    p.add_argument("out_dir")
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--pause", type=float, default=5.0)
    a = p.parse_args()
    sign_in()

    os.makedirs(a.out_dir, exist_ok=True)
    missing_path = os.path.join(a.out_dir, "missing.txt")
    missing = set()
    if os.path.exists(missing_path):
        missing = {int(l) for l in open(missing_path) if l.strip()}
    with open(a.ids_csv, newline="") as fh:
        ids = [int(r["source_id"]) for r in csv.DictReader(fh)]
    todo = [
        i for i in ids
        if i not in missing and not os.path.exists(os.path.join(a.out_dir, f"{i}.csv"))
    ]
    print(f"{len(ids)} sources, {len(ids) - len(todo)} done already, {len(todo)} to fetch", flush=True)

    for start in range(0, len(todo), a.batch):
        batch = todo[start:start + a.batch]
        found = fetch(batch, a.pause)
        for source, (header, rows) in found.items():
            write(os.path.join(a.out_dir, f"{source}.csv"), header, rows)
        absent = [i for i in batch if i not in found]
        if absent:
            with open(missing_path, "a") as fh:
                fh.writelines(f"{i}\n" for i in absent)
        print(f"{start + len(batch)}/{len(todo)}: {len(found)} written, {len(absent)} without data", flush=True)
        time.sleep(a.pause)


if __name__ == "__main__":
    sys.exit(main())
