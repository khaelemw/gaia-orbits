"""Fetch the DR4 non-single-star epoch flags per source through DataLink.

Usage:
  python -I -u scripts/fetch_nss_flags.py IDS_CSV OUT_DIR [--batch N] [--pause S]

The EPOCH_FLAGS_NSS product says, for each NSS solution of a source and each
field-of-view transit, which along-scan CCDs the solution used
(`al_ccd_used`, ten flags: the sky mapper then AF1 to AF9) and whether the
transit was used at all (`al_used`). The CCDs flagged sum to the solution's
`astrometric_n_good_obs_al`. Each source is written to OUT_DIR/<source_id>.csv
with columns solution_id, solution_type, transit_id, al_used and al_ccd_used
(ten characters, 1 or 0 per CCD in that order; empty for a solution without
astrometry). Sources without flags are
listed in OUT_DIR/missing.txt. Rerunning resumes. Set GAIA_CREDENTIALS as for
fetch_epoch_astrometry.py to run signed in.
"""
import argparse
import csv
import os
import sys
import time

from astroquery.gaia import Gaia

RELEASE = "Gaia DR4"
RETRIEVAL = "EPOCH_FLAGS_NSS"


def sign_in():
    path = os.environ.get("GAIA_CREDENTIALS")
    if path:
        Gaia.login(credentials_file=path)
        print("signed in to the Gaia archive", flush=True)


def flags(text):
    """'(false, true, ...)' as '01...'; empty where the solution has none
    (a masked value, as for solutions without astrometry)."""
    if text is None or str(text) in ("", "--", "masked"):
        return ""
    parts = [p.strip().lower() for p in str(text).strip("()[] ").split(",")]
    if len(parts) != 10 or any(p not in ("true", "false") for p in parts):
        raise ValueError(f"unexpected al_ccd_used {text!r}")
    return "".join("1" if p == "true" else "0" for p in parts)


def boolean(value):
    return "1" if str(value).strip().lower() in ("true", "1") else "0"


def fetch(ids, pause):
    for attempt in range(8):
        try:
            products = Gaia.load_data(ids=ids, data_release=RELEASE, retrieval_type=RETRIEVAL,
                                      data_structure="DATAMODEL_STANDARD", format="csv", verbose=False)
            break
        except Exception as e:  # the archive answers 503 or drops the connection when busy
            wait = pause * 2**attempt
            print(f"  busy or failed ({type(e).__name__}: {str(e)[:120]}); retry in {wait:.0f} s", flush=True)
            time.sleep(wait)
    else:
        raise RuntimeError("the archive kept refusing; rerun later to resume")
    found = {}
    for tables in products.values():
        for t in tables:
            t = t.to_table() if hasattr(t, "to_table") else t
            for row in t:
                found.setdefault(int(row["source_id"]), []).append([
                    str(row["solution_id"]), str(row["solution_type"]), str(row["transit_id"]),
                    boolean(row["al_used"]), flags(row["al_ccd_used"]),
                ])
    return found


def write(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["solution_id", "solution_type", "transit_id", "al_used", "al_ccd_used"])
        w.writerows(rows)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids_csv")
    p.add_argument("out_dir")
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--pause", type=float, default=2.0)
    a = p.parse_args()
    sign_in()
    os.makedirs(a.out_dir, exist_ok=True)
    missing_path = os.path.join(a.out_dir, "missing.txt")
    missing = {int(l) for l in open(missing_path) if l.strip()} if os.path.exists(missing_path) else set()
    with open(a.ids_csv, newline="") as fh:
        ids = [int(r["source_id"]) for r in csv.DictReader(fh)]
    todo = [i for i in ids if i not in missing and not os.path.exists(os.path.join(a.out_dir, f"{i}.csv"))]
    print(f"{len(ids)} sources, {len(ids) - len(todo)} done already, {len(todo)} to fetch", flush=True)
    t0 = time.time()
    for start in range(0, len(todo), a.batch):
        batch = todo[start:start + a.batch]
        found = fetch(batch, a.pause)
        for source, rows in found.items():
            write(os.path.join(a.out_dir, f"{source}.csv"), rows)
        absent = [i for i in batch if i not in found]
        if absent:
            with open(missing_path, "a") as fh:
                fh.writelines(f"{i}\n" for i in absent)
        print(f"{start + len(batch)}/{len(todo)}: {len(found)} written, {len(absent)} without flags; "
              f"{time.time() - t0:.0f} s", flush=True)
        time.sleep(a.pause)
    print(f"{len(todo)} sources in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
