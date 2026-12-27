"""Development study (roadmap step 10) on F1 to F3, and on the linear family L1 (preregistration
§5a): every method, every eps and n of the grid, R = 1,000 datasets per cell. On L1 the
fitted-Q method 13 and the uniform robust certificate (method 11) are added after the others, so
every other method keeps its position and its random stream. No held-out family can be run (the
runner refuses them).

Writes one CSV row per (dataset, method) to --out (results/raw/, not committed).

Usage: python scripts/dev_study.py --family F2 [--eps-index 0 1] [--reps 1000] [--workers 4]
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

from offcal.certifiers import track_a_methods
from offcal.trackb import SPIBB

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)
N_WEDGE = 5.0  # chosen by the protocol of preregistration §7.2 (docs/hyperparameters.md)


def methods(family="F1"):
    base = track_a_methods() + [SPIBB(n_wedge=N_WEDGE)]
    if family == "L1":
        from offcal.constructive import UniformRobustCertificate
        from offcal.linear import BootstrapFQE

        base += [BootstrapFQE(), UniformRobustCertificate()]
    return base


def _job(args):
    from offcal.runner import run_dataset

    family, e, j, reps, r = args
    return run_dataset(family, e, EPS_GRID[e], j, N_GRID[j], r, reps, methods(family))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["F1", "F2", "F3", "L1"])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eps-index", type=int, nargs="+", default=list(range(len(EPS_GRID))),
                    help="run only these eps cells, so that a long run can be split")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"results/raw/dev_{args.family}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(args.family, e, j, args.reps, r) for e in args.eps_index
            for j in range(len(N_GRID)) for r in range(args.reps)]
    t0 = time.time()
    with Pool(args.workers) as pool, out.open("w", newline="") as fh:
        writer = None
        for i, rows in enumerate(pool.imap(_job, jobs, chunksize=4)):
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["rho_delta_true"],
                                        extrasaction="ignore")
                writer.writeheader()
            writer.writerows(rows)
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(jobs)} datasets, {time.time() - t0:.0f} s", flush=True)
    print(f"{len(jobs)} datasets in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
