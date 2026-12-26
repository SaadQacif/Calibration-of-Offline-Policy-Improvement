"""Development-family pilot (preregistration §7.1). Exploratory: its rates are logged but cannot
change any hypothesis or threshold, and it runs on development families only.

The preregistered timing pilot is F1 and F3, methods 1, 6 and 7, R = 200, every eps and
n in {50, 1000}. This script runs every Track A method implemented so far on those cells;
``--families F1 F2 F3 --n 50 200 1000 5000`` gives the extended development run.

Writes one CSV row per (dataset, method) to --out (default results/raw/pilot.csv, not committed).

Usage: python scripts/pilot.py [--families F1 F3] [--n 50 1000] [--reps 200] [--workers 4]
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

from offcal.certifiers import track_a_methods
from offcal.runner import run_dataset

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)  # indices into this grid seed the data, as in the full study


def _job(args):
    family, eps_index, n, reps, replicate = args
    return run_dataset(family, eps_index, EPS_GRID[eps_index], N_GRID.index(n), n, replicate,
                       reps, track_a_methods())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["F1", "F3"])
    ap.add_argument("--n", nargs="+", type=int, default=[50, 1000])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/raw/pilot.csv")
    args = ap.parse_args()
    jobs = [(f, e, n, args.reps, r) for f in args.families for e in range(len(EPS_GRID))
            for n in args.n for r in range(args.reps)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(args.workers) as pool, out.open("w", newline="") as fh:
        writer = None
        for i, rows in enumerate(pool.imap(_job, jobs, chunksize=8)):
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)} datasets, {time.time() - t0:.0f} s", flush=True)
    print(f"{len(jobs)} datasets in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
