"""Operating characteristics of the H1 decision rule (PREREGISTRATION.md, section 3).

A family is "above" if the Wilson 95% lower bound of its pooled FIR exceeds tau = 0.10 and
"below" if the upper bound is under tau. H1 is supported if at least 4 of 6 families are above and
rejected if at least 3 are below. Probabilities are exact binomial sums.

Usage: python scripts/h1_operating_characteristics.py [pooled datasets per family]
"""

import sys

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)
TAU = 0.10
FAMILIES, SUPPORT_AT, REJECT_AT = 6, 4, 3


def wilson(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    p = x / n
    c = Z * Z / n
    centre = (p + c / 2) / (1 + c)
    half = Z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return centre - half, centre + half


def verdict_probabilities(fir: float, n: int) -> tuple[float, float]:
    x = np.arange(n + 1)
    pmf = stats.binom.pmf(x, n, fir)
    lo, hi = wilson(x, n)
    p_above, p_below = pmf[lo > TAU].sum(), pmf[hi < TAU].sum()
    supported = stats.binom.sf(SUPPORT_AT - 1, FAMILIES, p_above)
    rejected = stats.binom.sf(REJECT_AT - 1, FAMILIES, p_below)
    return float(supported), float(rejected)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    print(f"pooled datasets per family: {n}")
    print("true FIR  Pr(supported)  Pr(rejected)")
    for fir in (0.05, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13):
        s, r = verdict_probabilities(fir, n)
        print(f"{fir:8.2f}  {s:13.3f}  {r:12.3f}")
