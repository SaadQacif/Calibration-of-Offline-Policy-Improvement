"""Ablations of preregistration §6 on the development families (details in §6, v0.14).

Each ablation runs R = 200 datasets per cell, every fifth replicate of the study's 1,000
(0, 5, ..., 995), so every dataset and every F1 draw is shared with the main study and the two can
be compared dataset by dataset. Methods keep their study positions, and so their random streams,
wherever the ablation keeps them.

  reuse      every Track A method; the candidate is chosen on the whole dataset and the methods
             certify on the whole dataset
  alpha0.1   method 6 with prior strength 0.1
  alpha10    method 6 with prior strength 10
  gamma0.8   every method at gamma = 0.8 (reference policies and coverage recomputed)
  gamma0.95  every method at gamma = 0.95
  noise      methods 1, 2 and 4 with Gaussian noise of sd 0.1 x the range of one step's reward
             on the logged rewards (the other methods never read logged rewards)

Usage: python scripts/ablation_study.py --ablation reuse --family F2 [--workers 4]
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)
ABLATIONS = ("reuse", "alpha0.1", "alpha10", "gamma0.8", "gamma0.95", "noise")


def setup(name):
    """Methods and runner options of one ablation."""
    from offcal.certifiers import (
        DirichletPosterior,
        HCOPEBernstein,
        HCOPEStudentT,
        WISBootstrap,
        track_a_methods,
    )
    from offcal.trackb import SPIBB

    if name == "reuse":
        return track_a_methods(), {"split": False}
    if name.startswith("alpha"):
        a = float(name[5:])
        # keep method 6's study position (4) so its random stream is the study's
        return [None] * 4 + [DirichletPosterior(alpha0=a, name=f"posterior_a{a:g}")], {}
    if name.startswith("gamma"):
        return track_a_methods() + [SPIBB(n_wedge=5.0)], {"gamma": float(name[5:])}
    if name == "noise":
        return [HCOPEStudentT(), HCOPEBernstein(), WISBootstrap()], {"reward_noise": 0.1}
    raise ValueError(name)


class _Skip:
    name = "skip"

    def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
        import numpy as np

        return np.full(len(deltas), -np.inf)


def _job(args):
    from offcal.runner import run_dataset

    name, family, e, j, r = args
    methods, options = setup(name)
    methods = [m if m is not None else _Skip() for m in methods]
    rows = run_dataset(family, e, EPS_GRID[e], j, N_GRID[j], r, 1000, methods, **options)
    return [dict(row, ablation=name) for row in rows if row["method"] != "skip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", required=True, choices=ABLATIONS)
    ap.add_argument("--family", required=True, choices=["F1", "F2", "F3"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"results/raw/abl_{args.ablation}_{args.family}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(args.ablation, args.family, e, j, r) for e in range(len(EPS_GRID))
            for j in range(len(N_GRID)) for r in range(0, 1000, 5)]
    t0 = time.time()
    with Pool(args.workers) as pool, out.open("w", newline="") as fh:
        writer = None
        for i, rows in enumerate(pool.imap(_job, jobs, chunksize=4)):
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
