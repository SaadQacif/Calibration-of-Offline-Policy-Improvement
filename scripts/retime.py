"""Rerun, to time them, the datasets of a part that failed only by going over the 60 s limit.

Preregistration §8 counts a method that takes more than 60 s on a dataset as failing. How long a
method takes depends on the machine, so when a part was run on a slower machine, each dataset
that failed only by time (no error, a finite bound) is rerun here from the same seeds. Its bounds
must agree with the recorded ones to rounding; the rerun rows, with this machine's timings, go to
``results/raw/<part>.retimed.csv``. Reports give the results both with these rows and with the
recorded time-outs (scripts/extensions_report.py).

Usage: python scripts/retime.py ext_ensemble_calibrated_L1 [--workers 4]
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from offcal.parts import EPS_GRID, N_GRID, PARTS, run_job
from offcal.runner import TIME_LIMIT

RAW = Path("results/raw")
LEVELS = ("0.01", "0.05", "0.1", "0.2")


def _job(row: dict) -> tuple[int, int, int]:
    e = [repr(v) for v in EPS_GRID].index(repr(float(row["eps"])))
    j = [float(v) for v in N_GRID].index(float(row["n"]))
    return e, j, int(float(row["replicate"]))


def _run(args):
    part, job = args
    return job, run_job(PARTS[part], job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    src = RAW / f"{args.part}.csv"
    with src.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    slow = [r for r in rows if r["failed"] == "True" and not r["error"]
            and float(r["seconds"]) > TIME_LIMIT]
    by_job = {}
    for r in slow:
        by_job.setdefault(_job(r), []).append(r)
    with Pool(args.workers) as pool:
        results = sorted(pool.imap_unordered(_run, [(args.part, j) for j in by_job]))
    worst, secs, out = 0.0, [], []
    for job, new in results:
        old = {r["method"]: r for r in by_job[job]}
        for m in new:
            if m["method"] not in old:
                continue
            r = old[m["method"]]
            for d in LEVELS:
                a, b = float(m[f"lb_{d}"]), float(r[f"lb_{d}"])
                if a != b:
                    worst = max(worst, abs(a - b) / float(r["value_range"]))
            secs.append(float(m["seconds"]))
            out.append(m)
    if not worst < 1e-9:
        raise SystemExit(f"bounds differ from the recorded ones (largest {worst:.3g} of the "
                         "value range); not writing the retimed rows")
    dst = RAW / f"{args.part}.retimed.csv"
    with dst.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print(json.dumps({"part": args.part, "rerun": len(out), "largest_difference": worst,
                      "max_seconds": max(secs, default=0.0),
                      "median_seconds": float(np.median(secs)) if secs else 0.0,
                      "over_limit": sum(s > TIME_LIMIT for s in secs)}))


if __name__ == "__main__":
    main()
