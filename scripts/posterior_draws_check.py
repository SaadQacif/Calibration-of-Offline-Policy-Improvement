"""Method 6 with 399 posterior draws against the study's 1,999, on development data only.

Proposition 2 gives the same guarantee at any M: the bound is the k-th smallest of M draws with
k = floor(delta (M + 1)), and at delta = 0.05 that is the 20th of 399 (20/400) or the 100th of
1,999 (100/2000). What changes is Monte Carlo noise in the bound, and so power. This script reruns
method 6 with 399 draws on every fifth replicate of F1, F2 and F3 (14,400 datasets, the same
datasets as the study's 1,999-draw rows) and compares miss rates, certification and the bounds.

Usage: python scripts/posterior_draws_check.py [--workers 4]
"""

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from offcal.certifiers import DirichletPosterior
from offcal.parts import EPS_GRID, EVERY_FIFTH, N_GRID, _Skip
from offcal.runner import run_dataset, summarise, wilson

sys.path.insert(0, "scripts")
from dev_report import load  # noqa: E402

OUT = Path("results/raw/diag_posterior_399.csv")
DEV = {"F1": ["dev_F1.csv"], "F3": ["dev_F3.csv"],
       "F2": [f"dev_F2_e{e}.csv" for e in range(6)]}


def _run(job):
    fam, e, j, r = job
    # four placeholders keep method 6 on the random stream it has in the study (position 4)
    ms = [_Skip()] * 4 + [DirichletPosterior(n_samples=399, name="posterior_399")]
    rows = run_dataset(fam, e, EPS_GRID[e], j, N_GRID[j], r, 1000, ms)
    return [row for row in rows if row["method"] != "skip"]


def run(workers: int) -> None:
    jobs = [(f, e, j, r) for f in ("F1", "F2", "F3") for e in range(6) for j in range(4)
            for r in EVERY_FIFTH]
    writer = None
    with OUT.open("w", newline="") as fh, Pool(workers) as pool:
        for rows in pool.imap_unordered(_run, jobs, chunksize=16):
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


def report() -> None:
    new = load([OUT])
    print("| Family | M | miss rate at 0.05 | certified | power |")
    print("|---|---|---|---|---|")
    pairs = {}
    for f, files in DEV.items():
        base = [r for r in load([f"results/raw/{p}" for p in files])
                if r["method"] == "posterior" and r["replicate"] % 5 == 0]
        mine = [r for r in new if r["family"] == f]
        for label, rs in (("1,999", base), ("399", mine)):
            (s,) = summarise(rs, keys=("family",))
            print(f"| {f} | {label} | {s['bmr']:.3f} [{s['bmr_lo']:.3f}, {s['bmr_hi']:.3f}] | "
                  f"{s['certified']:.3f} | {s['power']:.3f} |")
        key = {(r["eps"], r["n"], r["replicate"]): r for r in base}
        pairs[f] = [(key[(r["eps"], r["n"], r["replicate"])], r) for r in mine]
    print("\nPaired on the same datasets, at delta = 0.05:\n")
    print("| Family | certification differs | miss differs | median abs. bound difference "
          "/ value range | 95th percentile |")
    print("|---|---|---|---|---|")
    for f, ps in pairs.items():
        cert = sum((a["lb_0.05"] > 0) != (b["lb_0.05"] > 0) for a, b in ps)
        miss = sum((a["lb_0.05"] > a["delta_true"]) != (b["lb_0.05"] > b["delta_true"])
                   for a, b in ps)
        d = np.array([abs(a["lb_0.05"] - b["lb_0.05"]) / a["value_range"] for a, b in ps])
        lo, hi = wilson(cert, len(ps))
        print(f"| {f} | {cert} of {len(ps)} [{lo:.4f}, {hi:.4f}] | {miss} | "
              f"{np.median(d):.4f} | {np.quantile(d, 0.95):.4f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        run(a.workers)
    report()
