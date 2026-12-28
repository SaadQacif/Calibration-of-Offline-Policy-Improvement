"""Time each backend on a part and print the rates as JSON (used by the Kaggle notebook).

Runs a few of the part's datasets with each backend and the given number of workers, into a
scratch folder that is discarded (offcal.parts.time_backends).

Usage: python scripts/time_backends.py dev_L1_e1 --backends numpy torch-cuda --workers 4
"""

import argparse
import json

from offcal.parts import time_backends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--backends", nargs="+", default=["numpy", "torch-cuda"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    print(json.dumps(time_backends(args.part, tuple(args.backends), args.workers)))


if __name__ == "__main__":
    main()
