"""Run named parts of the study (offcal.parts), in parallel and resumable.

Usage: python scripts/run_parts.py [part ...] [--out results/raw] [--workers 4] [--hours 11]
With no part names it runs offcal.parts.REMAINING in order. Set OFFCAL_BACKEND=torch to run the
batched evaluations on a GPU (offcal.backend).
"""

import argparse
import time

from offcal import backend
from offcal.parts import PARTS, REMAINING, run_part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=list(REMAINING))
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hours", type=float, default=None, help="stop cleanly after this long")
    args = ap.parse_args()
    unknown = [p for p in args.parts if p not in PARTS]
    if unknown:
        raise SystemExit(f"unknown parts: {unknown}")
    deadline = time.time() + 3600 * args.hours if args.hours else None
    print(f"backend: {backend.describe()}", flush=True)
    for name in args.parts:
        if not run_part(name, args.out, args.workers, deadline,
                        log=lambda s: print(s, flush=True)):
            if deadline is not None and time.time() > deadline:
                print("time budget reached; run again to resume")
                return
    print("all requested parts complete")


if __name__ == "__main__":
    main()
