"""Download the DR4 NssEpochFlags bulk files and extract given sources.

Usage:
  python -I -u scripts/fetch_nss_flags_bulk.py download BULK_DIR [--threads N]
  python -I -u scripts/fetch_nss_flags_bulk.py extract BULK_DIR IDS_CSV OUT_DIR

download: every parquet file of Gaia/gdr4/Non-single_stars/NssEpochFlags on
the ESA Gaia file server (listed in its _data_file_sizes.txt), into BULK_DIR
with the same relative paths, each checked against _MD5SUM.txt. Files
already present with the right MD5 are skipped, so a rerun resumes.

extract: for the sources in IDS_CSV (a `source_id` column), one CSV per
source in OUT_DIR, as scripts/fetch_nss_flags.py writes them: solution_id,
solution_type, transit_id, al_used, al_ccd_used (ten characters, 1 or 0 for
the sky mapper then AF1 to AF9; empty where the solution has none).
"""
import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Non-single_stars/NssEpochFlags/"


def text(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read().decode()


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(rel, size, md5, bulk):
    path = os.path.join(bulk, rel)
    if os.path.exists(path) and os.path.getsize(path) == size and md5_of(path) == md5:
        return rel, "present"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(6):
        try:
            tmp = path + ".tmp"
            with urllib.request.urlopen(BASE + rel, timeout=300) as r, open(tmp, "wb") as fh:
                while block := r.read(1 << 20):
                    fh.write(block)
            if os.path.getsize(tmp) != size or md5_of(tmp) != md5:
                raise IOError("size or MD5 mismatch")
            os.replace(tmp, path)
            return rel, "fetched"
        except Exception as e:  # noqa: BLE001 - retried, then reported
            err = e
            time.sleep(5 * 2**attempt)
    return rel, f"failed: {err}"


def download(bulk, threads):
    sizes = {}
    for line in text(BASE + "_data_file_sizes.txt").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(".parquet"):
            sizes[parts[0].removeprefix("./")] = int(parts[1])
    sums = {}
    for line in text(BASE + "_MD5SUM.txt").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[-1].removeprefix("./").lstrip("*")] = parts[0].lower()
    missing = [rel for rel in sizes if rel not in sums]
    if missing:
        raise SystemExit(f"{len(missing)} files have no MD5, e.g. {missing[0]}")
    total = sum(sizes.values())
    print(f"{len(sizes)} files, {total / 1e9:.2f} GB", flush=True)
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(threads) as pool:
        jobs = [pool.submit(get, rel, sizes[rel], sums[rel], bulk) for rel in sorted(sizes)]
        for job in as_completed(jobs):
            rel, status = job.result()
            done += 1
            if status.startswith("failed"):
                failed.append(rel)
                print(f"{rel}: {status}", flush=True)
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} files; {time.time() - t0:.0f} s", flush=True)
    print(f"done: {len(sizes) - len(failed)} files verified, {len(failed)} failed; {time.time() - t0:.0f} s", flush=True)
    return 1 if failed else 0


def flags(value):
    if value is None:
        return ""
    v = list(value)
    if len(v) != 10:
        raise ValueError(f"al_ccd_used of length {len(v)}")
    return "".join("1" if x else "0" for x in v)


def extract(bulk, ids_csv, out):
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    with open(ids_csv, newline="") as fh:
        ids = sorted({int(r["source_id"]) for r in csv.DictReader(fh)})
    files = sorted(os.path.join(root, f) for root, _, fs in os.walk(bulk) for f in fs if f.endswith(".parquet"))
    data = ds.dataset(files, format="parquet")
    columns = ["source_id", "solution_id", "solution_type", "transit_id", "al_used", "al_ccd_used"]
    table = data.to_table(columns=columns, filter=pc.field("source_id").isin(ids))
    rows = {}
    for r in table.to_pylist():
        rows.setdefault(r["source_id"], []).append([
            str(r["solution_id"]), r["solution_type"], str(r["transit_id"]),
            "1" if r["al_used"] else "0", flags(r["al_ccd_used"]),
        ])
    os.makedirs(out, exist_ok=True)
    for source, rs in rows.items():
        path = os.path.join(out, f"{source}.csv")
        with open(path + ".tmp", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["solution_id", "solution_type", "transit_id", "al_used", "al_ccd_used"])
            w.writerows(rs)
        os.replace(path + ".tmp", path)
    absent = [i for i in ids if i not in rows]
    with open(os.path.join(out, "missing.txt"), "w") as fh:
        fh.writelines(f"{i}\n" for i in absent)
    print(f"{len(ids)} sources: {len(rows)} with flags ({len(table)} rows), {len(absent)} without", flush=True)
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["download", "extract"])
    p.add_argument("bulk")
    p.add_argument("ids_csv", nargs="?")
    p.add_argument("out", nargs="?")
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    if a.command == "download":
        return download(a.bulk, a.threads)
    return extract(a.bulk, a.ids_csv, a.out)


if __name__ == "__main__":
    sys.exit(main())
