"""Run the confirmatory study (PREREGISTRATION.md v1.0, §8): all 42 parts, resumably.

The runner refuses every held-out arm unless the preregistration-v1.0 tag exists and the protocol
is unchanged since it. Parts already finished, with markers that match, are skipped.

Usage: python scripts/run_confirmatory.py results/raw [workers]
"""

import sys
import time

from offcal import confirmatory as cf


def main() -> None:
    out = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if not cf.heldout_allowed():
        raise SystemExit(f"the {cf.FREEZE_TAG} tag is missing or the protocol changed since it")
    t0 = time.time()
    for arm in cf.ARMS:
        for i in range(len(cf.EPS_GRID)):
            cf.run_part(arm, i, out, workers=workers)
    parts = len(cf.ARMS) * len(cf.EPS_GRID)
    print(f"all {parts} parts complete, {(time.time() - t0) / 3600:.2f} h of wall time")


if __name__ == "__main__":
    main()
