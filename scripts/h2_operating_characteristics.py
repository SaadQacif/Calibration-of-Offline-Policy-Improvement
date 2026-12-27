"""Operating characteristics of the H2 decision rules (PREREGISTRATION.md, section 3).

Matched case: the pooled bound-miss rate over N independent datasets is Binomial(N, p). Under
Proposition 2 and a posterior law of Delta without atoms, p = k / (M + 1) = delta = 0.05 exactly.
The v0.10 rule ("supported" if the Wilson upper bound is at most delta, "rejected" if the lower
bound exceeds delta) is evaluated for comparison with the v0.11 equivalence rule: supported if
the Wilson interval lies inside [delta - eta, delta + eta], rejected if it lies wholly outside it.

Misspecification arms: supported if the Wilson upper bound is at most 2 delta, rejected if the
lower bound exceeds 2 delta. Probabilities are exact binomial sums.

Usage: python scripts/h2_operating_characteristics.py
"""

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)
DELTA, ETA = 0.05, 0.01


def wilson(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    p = x / n
    c = Z * Z / n
    centre = (p + c / 2) / (1 + c)
    half = Z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return centre - half, centre + half


def probabilities(p: float, n: int, rule: str) -> tuple[float, float]:
    x = np.arange(n + 1)
    pmf = stats.binom.pmf(x, n, p)
    lo, hi = wilson(x, n)
    if rule == "v0.10":
        sup, rej = hi <= DELTA, lo > DELTA
    elif rule == "equivalence":
        sup = (lo >= DELTA - ETA) & (hi <= DELTA + ETA)
        rej = (lo > DELTA + ETA) | (hi < DELTA - ETA)
    elif rule == "misspecified":
        sup, rej = hi <= 2 * DELTA, lo > 2 * DELTA
    else:
        raise ValueError(rule)
    return float(pmf[sup].sum()), float(pmf[rej].sum())


def main():
    print("v0.10 rule at a true rate of exactly 0.05:")
    for n in (1000, 4000, 24000):
        x = np.arange(n + 1)
        hi = wilson(x, n)[1]
        most = int(x[hi <= DELTA].max())
        s, r = probabilities(DELTA, n, "v0.10")
        print(f"  N = {n:6d}: supported needs at most {most} misses; "
              f"Pr(supported) = {s:.3f}, Pr(rejected) = {r:.3f}")
    n = 24000
    rates = (0.030, 0.035, 0.038, 0.040, 0.045, 0.050, 0.055, 0.060, 0.062, 0.065, 0.070)
    print(f"\nequivalence rule, eta = {ETA}, N = {n}:")
    print("| True BMR | " + " | ".join(f"{p:.3f}" for p in rates) + " |")
    print("|---|" + "---|" * len(rates))
    vals = [probabilities(p, n, "equivalence") for p in rates]
    print("| Pr(supported) | " + " | ".join(f"{s:.3f}" for s, _ in vals) + " |")
    print("| Pr(rejected) | " + " | ".join(f"{r:.3f}" for _, r in vals) + " |")
    rates = (0.080, 0.090, 0.095, 0.100, 0.105, 0.110, 0.120)
    print(f"\nmisspecification arm, N = {n}:")
    print("| True BMR | " + " | ".join(f"{p:.3f}" for p in rates) + " |")
    print("|---|" + "---|" * len(rates))
    vals = [probabilities(p, n, "misspecified") for p in rates]
    print("| Pr(supported) | " + " | ".join(f"{s:.3f}" for s, _ in vals) + " |")
    print("| Pr(rejected) | " + " | ".join(f"{r:.3f}" for _, r in vals) + " |")


if __name__ == "__main__":
    main()
