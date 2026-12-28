"""Exploratory methods 11 and 12 on the development families (preregistration §5a).

Method 11 (uniform robust certificate) runs with R = 1,000 datasets per cell, method 12
(simulation-calibrated ensemble) with R = 200, as §5a states. The datasets are the study's: the
same seeds give the same data as scripts/dev_study.py for the same cell and replicate. With
R = 200 the replicates are every fifth one of the study's 1,000 (0, 5, ..., 995), so that every
dataset, and for F1 and L1 every one of the 50 MDP draws, is shared with the study and the two
can be compared dataset by dataset. Each method's random stream is that of position 0.

Usage: python scripts/extension_study.py --method ensemble_calibrated --family F2 [--workers 4]
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

from offcal.constructive import SimulationCalibratedEnsemble, UniformRobustCertificate

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)
METHODS = {"robust_uniform": (UniformRobustCertificate, 1000),
           "ensemble_calibrated": (SimulationCalibratedEnsemble, 200)}


def _job(args):
    from offcal.runner import run_dataset

    method, family, e, j, reps, r = args
    return run_dataset(family, e, EPS_GRID[e], j, N_GRID[j], r, reps, [METHODS[method][0]()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--family", required=True, choices=["F1", "F2", "F3", "L1"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    reps = METHODS[args.method][1]
    stride = 1000 // reps  # replicates 0, stride, 2 stride, ... of the study's 1,000
    out = Path(args.out or f"results/raw/ext_{args.method}_{args.family}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(args.method, args.family, e, j, 1000, r) for e in range(len(EPS_GRID))
            for j in range(len(N_GRID)) for r in range(0, 1000, stride)]
    t0 = time.time()
    with Pool(args.workers) as pool, out.open("w", newline="") as fh:
        writer = None
        for i, rows in enumerate(pool.imap(_job, jobs, chunksize=2)):
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["rho_delta_true"],
                                        extrasaction="ignore")
                writer.writeheader()
            writer.writerows(rows)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)} datasets, {time.time() - t0:.0f} s", flush=True)
    print(f"{len(jobs)} datasets in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
