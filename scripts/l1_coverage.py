"""Exact coverage C* of the linear family L1 over its 50 draws (preregistration §5a).

Method-independent, like scripts/coverage_table.py for F1 to F3.

Usage: python scripts/l1_coverage.py
"""

import numpy as np

from offcal.coverage import cell_coverage, optimal_policy, reference_policy
from offcal.linear import l1

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)


def main():
    rows = []
    for seed in range(50):
        m = l1(seed)
        pi_ref, _ = reference_policy(m)
        pi_star = optimal_policy(m)
        rows.append([cell_coverage(m, pi_ref, e, pi_star) for e in EPS_GRID])
    rows = np.array(rows)
    print("| L1 | " + " | ".join(f"ε = {e}" for e in EPS_GRID) + " |")
    print("|---|" + "---|" * len(EPS_GRID))
    print("| median C* | " + " | ".join(f"{c:.1f}" for c in np.median(rows, 0)) + " |")
    print("| share with C* ≥ 10 | " + " | ".join(f"{s:.2f}" for s in (rows >= 10).mean(0))
          + " |")


if __name__ == "__main__":
    main()
