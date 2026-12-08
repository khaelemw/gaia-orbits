"""Fit sources as their epoch files arrive, in rounds.

Usage:
  python -I -u scripts/fit_as_downloaded.py EPOCH_DIR FETCH_LOG OUT_DIR [--every S] [--threads N]

Each round fits, with `gaia-orbits orbit`, every EPOCH_DIR/<source_id>.csv
not tried before, into OUT_DIR/round_NNN.csv (its messages in
round_NNN.log), and adds the ids to OUT_DIR/tried.txt, so a source that
fails is not retried and a rerun resumes. Files appear whole (the fetchers
write a .tmp and rename it). It stops after a round that finds nothing new
once FETCH_LOG has its final summary line.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

BIN = os.path.join("target", "release", "gaia-orbits.exe" if os.name == "nt" else "gaia-orbits")


def finished(log):
    return os.path.exists(log) and any(" sources in " in l for l in open(log, errors="replace"))


def rounds(out_dir):
    """The rounds' fit files (round_NNN.csv), not their id lists."""
    return [f for f in glob.glob(os.path.join(out_dir, "round_*.csv")) if not f.endswith("_ids.csv")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("epoch_dir")
    p.add_argument("fetch_log")
    p.add_argument("out_dir")
    p.add_argument("--every", type=float, default=300)
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tried_path = os.path.join(a.out_dir, "tried.txt")
    tried = {l.strip() for l in open(tried_path)} if os.path.exists(tried_path) else set()
    n = len(rounds(a.out_dir))
    while True:
        done = finished(a.fetch_log)
        ready = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.epoch_dir, "*.csv")))
        todo = [s for s in ready if s not in tried]
        if todo:
            n += 1
            ids = os.path.join(a.out_dir, f"round_{n:03d}_ids.csv")
            with open(ids, "w") as fh:
                fh.write("source_id\n" + "".join(f"{s}\n" for s in todo))
            out = os.path.join(a.out_dir, f"round_{n:03d}.csv")
            t = time.time()
            with open(os.path.join(a.out_dir, f"round_{n:03d}.log"), "w") as log:
                code = subprocess.call([BIN, "orbit", ids, a.epoch_dir, out, "--threads", str(a.threads)],
                                       stdout=log, stderr=subprocess.STDOUT)
            fitted = max(sum(1 for _ in open(out)) - 1, 0) if os.path.exists(out) else 0
            with open(tried_path, "a") as fh:
                fh.writelines(f"{s}\n" for s in todo)
            tried.update(todo)
            total = sum(max(sum(1 for _ in open(f)) - 1, 0) for f in rounds(a.out_dir))
            print(f"round {n}: {fitted} of {len(todo)} fitted in {time.time() - t:.0f} s (exit {code}); "
                  f"{total} fitted of {len(tried)} tried in all", flush=True)
        elif done:
            print(f"download finished and every file tried: {len(tried)}", flush=True)
            return 0
        if not todo:
            time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
