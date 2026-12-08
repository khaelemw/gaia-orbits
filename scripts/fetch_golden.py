"""Fetch Gaia DR4 epoch astrometry from the bulk "golden sample" (G < 16).

Usage:
  python -I -u scripts/fetch_golden.py IDS_CSV OUT_DIR
  python -I -u scripts/fetch_golden.py --window SOURCE_ID

The archive publishes epoch astrometry in bulk only for sources brighter
than G = 16, as Parquet files on its CDN. They are grouped by HEALPix pixel
(`region=<base pixel><quad digits>`) and sorted by source_id, so a source's
region follows from its id (the level-12 pixel is source_id >> 35), and each
row group's source_id range is in the file footer. A row group (about 130
MB, about 1,400 sources) is the smallest piece that can be read, so this
reads every row group the requested ids fall in once, for all of them:
samples drawn from a source_id window cost about 100 kB a source, scattered
ones about 130 MB a source. `--window` prints the source_id range of the row
group holding a given source, to draw a sample from (sample.py --ids).

Output is the same as fetch_epoch_astrometry.py: OUT_DIR/<source_id>.csv,
one row per CCD, and ids not in the golden sample in OUT_DIR/missing.txt.
Rerunning skips sources done.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import fsspec
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/"
CACHE = os.path.join("data", "golden")


def cell(value):
    """A CSV cell: empty for missing or NaN, exact repr for floats."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return "" if math.isnan(value) else repr(value)
    return str(value)


def flatten(table):
    """Rows per CCD from a table with one row per transit."""
    lists = [f.name for f in table.schema if pa.types.is_list(f.type)]
    scalars = [f.name for f in table.schema if not pa.types.is_list(f.type)]
    header = scalars + ["ccd"] + lists
    rows = []
    for r in table.to_pylist():
        width = max((len(r[n]) for n in lists if r[n] is not None), default=1)
        for k in range(width):
            rows.append(
                [cell(r[n]) for n in scalars]
                + [str(k)]
                + [cell(r[n][k]) if r[n] is not None and k < len(r[n]) else "" for n in lists]
            )
    return header, rows


def write(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def files_by_region(fs):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "_data_file_sizes.txt")
    if not os.path.exists(path):
        with fs.open(BASE + "_data_file_sizes.txt") as src, open(path + ".tmp", "wb") as dst:
            dst.write(src.read())
        os.replace(path + ".tmp", path)
    regions = {}
    for line in open(path):
        if line.startswith("./data/"):
            f = line.split()[0][2:]
            regions.setdefault(f.split("/")[1].split("=")[1], []).append(f)
    return regions


def region_of(source, regions):
    pix = source >> 35
    path = "0123456789AB"[pix >> 24] + "".join(str((pix >> (2 * k)) & 3) for k in range(11, -1, -1))
    matches = [r for r in regions if path.startswith(r)]
    return max(matches, key=len) if matches else None


def row_groups(fs, f):
    """[(group, min id, max id)] of a file, cached."""
    path = os.path.join(CACHE, "footers.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if f not in cache:
        md = pq.ParquetFile(fs.open(BASE + f)).metadata
        col = md.schema.to_arrow_schema().get_field_index("source_id")
        cache[f] = [
            (g, md.row_group(g).column(col).statistics.min, md.row_group(g).column(col).statistics.max)
            for g in range(md.num_row_groups)
        ]
        json.dump(cache, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
    return cache[f]


def locate(fs, source, regions):
    """(file, group, min id, max id) holding `source`, or None."""
    region = region_of(source, regions)
    for f in regions.get(region, []):
        for g, lo, hi in row_groups(fs, f):
            if lo <= source <= hi:
                return f, g, lo, hi
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids_csv", nargs="?")
    p.add_argument("out_dir", nargs="?")
    p.add_argument("--window", type=int)
    a = p.parse_args()
    fs = fsspec.filesystem("https", block_size=1 << 20)
    regions = files_by_region(fs)

    if a.window is not None:
        hit = locate(fs, a.window, regions)
        print("not in the golden sample" if hit is None else f"{hit[0]} group {hit[1]}: {hit[2]} {hit[3]}")
        return

    os.makedirs(a.out_dir, exist_ok=True)
    missing_path = os.path.join(a.out_dir, "missing.txt")
    missing = {int(l) for l in open(missing_path) if l.strip()} if os.path.exists(missing_path) else set()
    with open(a.ids_csv, newline="") as fh:
        ids = [int(r["source_id"]) for r in csv.DictReader(fh)]
    todo = [i for i in ids if i not in missing and not os.path.exists(os.path.join(a.out_dir, f"{i}.csv"))]
    print(f"{len(ids)} sources, {len(ids) - len(todo)} done already, {len(todo)} to fetch", flush=True)

    groups, absent = {}, []
    for i in todo:
        hit = locate(fs, i, regions)
        if hit is None:
            absent.append(i)
        else:
            groups.setdefault(hit[:2], []).append(i)
    print(f"{len(groups)} row groups to read", flush=True)

    for n, ((f, g), wanted) in enumerate(sorted(groups.items()), 1):
        t0 = time.time()
        table = pq.ParquetFile(fs.open(BASE + f)).read_row_group(g)
        table = table.filter(pc.is_in(table["source_id"], value_set=pa.array(wanted, pa.int64())))
        found = set()
        for source in set(table["source_id"].to_pylist()):
            header, rows = flatten(table.filter(pc.equal(table["source_id"], source)))
            write(os.path.join(a.out_dir, f"{source}.csv"), header, rows)
            found.add(source)
        absent += [i for i in wanted if i not in found]
        print(f"{n}/{len(groups)} {f.split('/')[-1]} group {g}: {len(found)} of {len(wanted)} in {time.time() - t0:.0f} s", flush=True)
    if absent:
        with open(missing_path, "a") as fh:
            fh.writelines(f"{i}\n" for i in absent)
        print(f"{len(absent)} not in the golden sample", flush=True)


if __name__ == "__main__":
    sys.exit(main())
