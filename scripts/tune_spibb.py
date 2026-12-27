"""Hyperparameter search for SPIBB's N_wedge on the development families (preregistration §7.2).

Every development cell (F1 to F3, every eps, n in {50, 200, 1000, 5000}), R = 200 datasets per
cell, the eight values of N_wedge. Writes one row per (dataset, N_wedge) to --out (not committed)
and prints the selection table and the chosen value.

Usage: python scripts/tune_spibb.py [--workers 4]
"""

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from offcal.runner import run_dataset, wilson
from offcal.trackb import SPIBB

GRID = (5, 7, 10, 15, 20, 30, 50, 100)
EPS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)
REPS, DELTA = 200, 0.05


def _job(args):
    fam, e, n, r = args
    return run_dataset(fam, e, EPS[e], N_GRID.index(n), n, r, REPS,
                       [SPIBB(n_wedge=float(k), name=f"spibb_{k}") for k in GRID])


def select(rows):
    """Apply §7.2: power among calibrated configurations, then the stated tie-break."""
    table = []
    for k in GRID:
        rs = [r for r in rows if r["method"] == f"spibb_{k}"]
        lb, d = np.array([r["lb_0.05"] for r in rs]), np.array([r["delta_true"] for r in rs])
        rng_ = np.array([r["value_range"] for r in rs])
        miss = int((lb > d).sum())
        big = d >= 0.1 * rng_
        unsafe = int((d < 0).sum())
        table.append(dict(n_wedge=k, datasets=len(rs), bmr=miss / len(rs),
                          bmr_hi=wilson(miss, len(rs))[1],
                          power=float((lb[big] > 0).mean()) if big.any() else float("nan"),
                          unsafe=unsafe / len(rs), unsafe_hi=wilson(unsafe, len(rs))[1],
                          mean_improvement=float(d.mean())))
    ok = [t for t in table if t["bmr_hi"] <= DELTA]
    pool = ok if ok else [min(table, key=lambda t: t["bmr"])]
    best_power = max(t["power"] for t in pool)
    tied = [t for t in pool if t["power"] == best_power]
    if len(tied) == 1:
        return table, tied[0]["n_wedge"], "power"
    safe = [t for t in tied if t["unsafe_hi"] <= DELTA]
    if safe:
        return table, max(safe, key=lambda t: t["mean_improvement"])["n_wedge"], "tie-break"
    return table, min(tied, key=lambda t: t["unsafe"])["n_wedge"], "tie-break, none safe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/raw/tune_spibb.csv")
    args = ap.parse_args()
    jobs = [(f, e, n, r) for f in ("F1", "F2", "F3") for e in range(len(EPS)) for n in N_GRID
            for r in range(REPS)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    with Pool(args.workers) as pool, out.open("w", newline="") as fh:
        writer = None
        for i, rs in enumerate(pool.imap(_job, jobs, chunksize=8)):
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rs[0]))
                writer.writeheader()
            writer.writerows(rs)
            rows.extend(rs)
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(jobs)} datasets, {time.time() - t0:.0f} s", flush=True)
    table, chosen, how = select(rows)
    print("\n| N∧ | BMR | BMR upper | power | J(π) < J(π_b) | upper | mean Δ |")
    print("|---|---|---|---|---|---|---|")
    for t in table:
        print(f"| {t['n_wedge']} | {t['bmr']:.4f} | {t['bmr_hi']:.4f} | {t['power']:.3f} | "
              f"{t['unsafe']:.4f} | {t['unsafe_hi']:.4f} | {t['mean_improvement']:.4f} |")
    print(f"\nchosen N∧ = {chosen} ({how}); {len(jobs)} datasets in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
