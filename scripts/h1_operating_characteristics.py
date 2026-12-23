"""Operating characteristics of the H1 decision rule (PREREGISTRATION.md, section 3).

A family is "above" if the Wilson 95% lower bound of its pooled FIR exceeds tau = 0.10 and
"below" if the upper bound is under tau. H1 is supported if at least 4 of 6 families are above and
rejected if at least 3 are below. If families are dropped under the minimum-data rule, with m
left, the thresholds become ceil(2m/3) above and ceil(m/2) below. Probabilities are exact
binomial sums.

Usage: python scripts/h1_operating_characteristics.py [pooled datasets per family] [families m]
"""

import math
import sys

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)
TAU = 0.10


def thresholds(m: int) -> tuple[int, int]:
    """(families above needed to support, families below needed to reject) with m families."""
    return math.ceil(2 * m / 3), math.ceil(m / 2)


def wilson(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    p = x / n
    c = Z * Z / n
    centre = (p + c / 2) / (1 + c)
    half = Z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return centre - half, centre + half


def verdict_probabilities(fir: float, n: int, m: int = 6) -> tuple[float, float]:
    x = np.arange(n + 1)
    pmf = stats.binom.pmf(x, n, fir)
    lo, hi = wilson(x, n)
    p_above, p_below = pmf[lo > TAU].sum(), pmf[hi < TAU].sum()
    support_at, reject_at = thresholds(m)
    supported = stats.binom.sf(support_at - 1, m, p_above)
    rejected = stats.binom.sf(reject_at - 1, m, p_below)
    return float(supported), float(rejected)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    m = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    print(f"pooled datasets per family: {n}; families: {m}; thresholds {thresholds(m)}")
    print("true FIR  Pr(supported)  Pr(rejected)")
    for fir in (0.05, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13):
        s, r = verdict_probabilities(fir, n, m)
        print(f"{fir:8.2f}  {s:13.3f}  {r:12.3f}")
