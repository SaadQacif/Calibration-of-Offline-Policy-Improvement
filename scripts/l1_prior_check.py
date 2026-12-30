"""The posterior method (method 6) on L1 at n = 1,000 with prior strengths 0.1 and 10.

A diagnostic written after the linear family's results had been seen (docs/linear_family.md), not
part of the preregistration. It reruns method 6 with Dirichlet concentration 0.1 and 10 in place
of 1, on every fifth replicate of the six cells at n = 1,000 (1,200 datasets per prior, shared
with the study), and compares the miss rates on the same datasets.

Usage: python scripts/l1_prior_check.py [--workers 4]   (about 20 minutes on 4 cores)
"""

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

from offcal.parts import EVERY_FIFTH, Part, run_job
from offcal.runner import summarise

sys.path.insert(0, "scripts")
from dev_report import load  # noqa: E402

OUT = Path("results/raw/diag_l1_prior.csv")
PRIORS = ("posterior_a0.1", "posterior_a10")
N_INDEX = 2  # n = 1,000


def _run(job):
    methods, e, r = job
    return run_job(Part("diag_l1_prior", "L1", (e,), EVERY_FIFTH, methods), (e, N_INDEX, r))


def run(workers: int) -> None:
    jobs = [(m, e, r) for m in PRIORS for e in range(6) for r in range(0, 1000, 5)]
    writer = None
    with OUT.open("w", newline="") as fh, Pool(workers) as pool:
        for rows in pool.imap_unordered(_run, jobs, chunksize=4):
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


def report() -> None:
    new = load([OUT])
    base = [r for r in load([f"results/raw/dev_L1_e{e}.csv" for e in range(6)])
            if r["method"] == "posterior" and r["n"] == 1000 and int(r["replicate"]) % 5 == 0]
    by_key = {(r["eps"], r["replicate"]): r for r in base}
    print("| Prior strength | datasets | BMR at 0.05 | misses only here | misses only at 1 |")
    print("|---|---|---|---|---|")
    for label, rs in [("1 (study)", base)] + [(m.split("_a")[1], [r for r in new
                                                                    if r["method"] == m])
                                               for m in PRIORS]:
        (s,) = summarise(rs, keys=("family",))
        miss = [r["lb_0.05"] > r["delta_true"] for r in rs]
        ref = [by_key[(r["eps"], r["replicate"])] for r in rs]
        ref_miss = [r["lb_0.05"] > r["delta_true"] for r in ref]
        only = sum(a and not b for a, b in zip(miss, ref_miss, strict=True))
        only_ref = sum(b and not a for a, b in zip(miss, ref_miss, strict=True))
        print(f"| {label} | {len(rs)} | {s['bmr']:.3f} [{s['bmr_lo']:.3f}, {s['bmr_hi']:.3f}] | "
              f"{only} | {only_ref} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.report_only:
        run(args.workers)
    report()
