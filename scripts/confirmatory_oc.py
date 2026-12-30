"""Operating characteristics of the confirmatory decision rules (PREREGISTRATION.md v1.0, §3).

Intervals are Clopper-Pearson 95% intervals. Within one family the datasets are independent
Bernoulli trials whose miss probabilities may differ (cells, MDP draws); Hoeffding (1956, Theorem
4) shows that for such a sum the upper tail beyond the mean plus one and the lower tail below the
mean minus one are no heavier than those of a binomial with the same mean, so the binomial error
probabilities computed here bound those of the actual design whenever the critical counts lie at
least one count beyond the mean, which holds at every sample size used here. Probabilities are
exact binomial sums; a value printed as "< 0.0005" is positive but below that.

Usage: python scripts/confirmatory_oc.py
"""

import numpy as np
from scipy import stats

ALPHA = 0.05
TAU = 0.10
LOW_SETS = {"G2": 16000, "G3": 3600, "G4": 5964}  # low-coverage datasets (exact C*, method-free)
MATCHED_N = 24000
DELTA, ETA = 0.05, 0.01


def cp(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    lo = np.where(x == 0, 0.0, stats.beta.ppf(ALPHA / 2, x, n - x + 1))
    hi = np.where(x == n, 1.0, stats.beta.ppf(1 - ALPHA / 2, x + 1, n - x))
    return lo, hi


def fmt(p: float) -> str:
    return "< 0.0005" if 0 < p < 0.0005 else f"{p:.3f}"


def family_class_probs(n: int, p: float) -> tuple[float, float]:
    """Pr(above), Pr(below) for one family with n datasets at true rate p."""
    x = np.arange(n + 1)
    pmf = stats.binom.pmf(x, n, p)
    lo, hi = cp(x, n)
    return float(pmf[lo > TAU].sum()), float(pmf[hi < TAU].sum())


def investigation_one(p: float) -> tuple[float, float]:
    """Pr(supported: at least 2 of 3 above), Pr(rejected: at least 2 of 3 below)."""
    probs = [family_class_probs(n, p) for n in LOW_SETS.values()]
    sup = rej = 0.0
    for mask in range(8):
        pa = pb = 1.0
        k_above = k_below = 0
        for i, (a, b) in enumerate(probs):
            if mask >> i & 1:
                pa *= a
                pb *= b
                k_above += 1
                k_below += 1
            else:
                pa *= 1 - a
                pb *= 1 - b
        if k_above >= 2:
            sup += pa
        if k_below >= 2:
            rej += pb
    return sup, rej


def matched(p: float) -> tuple[float, float]:
    x = np.arange(MATCHED_N + 1)
    pmf = stats.binom.pmf(x, MATCHED_N, p)
    lo, hi = cp(x, MATCHED_N)
    passes = (lo >= DELTA - ETA) & (hi <= DELTA + ETA)
    fails = (hi < DELTA - ETA) | (lo > DELTA + ETA)
    return float(pmf[passes].sum()), float(pmf[fails].sum())


def misspecified(p: float) -> tuple[float, float]:
    x = np.arange(MATCHED_N + 1)
    pmf = stats.binom.pmf(x, MATCHED_N, p)
    lo, hi = cp(x, MATCHED_N)
    return float(pmf[hi <= 2 * DELTA].sum()), float(pmf[lo > 2 * DELTA].sum())


def main() -> None:
    print("Investigation I, all three families at the same true miss rate")
    print("| True BMR | " + " | ".join(f"{p:.2f}" for p in (0.05, 0.08, 0.09, 0.10, 0.11, 0.12,
                                                             0.13)) + " |")
    rows = [investigation_one(p) for p in (0.05, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13)]
    print("| Pr(supported) | " + " | ".join(fmt(s) for s, _ in rows) + " |")
    print("| Pr(rejected) | " + " | ".join(fmt(r) for _, r in rows) + " |")
    print("\nOne family alone, Pr(above) and Pr(below)")
    for name, n in LOW_SETS.items():
        vals = [family_class_probs(n, p) for p in (0.08, 0.09, 0.10, 0.11, 0.12)]
        half = (cp(np.array([round(0.1 * n)]), n)[1] - cp(np.array([round(0.1 * n)]), n)[0])[0] / 2
        print(f"{name} (n = {n}, half-width at 0.10: {half:.4f}): "
              + ", ".join(f"p={p:.2f}: {fmt(a)}/{fmt(b)}"
                          for p, (a, b) in zip((0.08, 0.09, 0.10, 0.11, 0.12), vals, strict=True)))
    print("\nInvestigation II, matched arm (equivalence to 0.05 within 0.01)")
    ps = (0.035, 0.038, 0.040, 0.042, 0.045, 0.050, 0.055, 0.058, 0.060, 0.062, 0.065)
    vals = [matched(p) for p in ps]
    print("| True BMR | " + " | ".join(f"{p:.3f}" for p in ps) + " |")
    print("| Pr(passes) | " + " | ".join(fmt(a) for a, _ in vals) + " |")
    print("| Pr(fails) | " + " | ".join(fmt(b) for _, b in vals) + " |")
    print("\nInvestigation II, each misspecified arm (at most 0.10)")
    ps = (0.090, 0.095, 0.100, 0.105, 0.110)
    vals = [misspecified(p) for p in ps]
    print("| True BMR | " + " | ".join(f"{p:.3f}" for p in ps) + " |")
    print("| Pr(passes) | " + " | ".join(fmt(a) for a, _ in vals) + " |")
    print("| Pr(fails) | " + " | ".join(fmt(b) for _, b in vals) + " |")


if __name__ == "__main__":
    main()
