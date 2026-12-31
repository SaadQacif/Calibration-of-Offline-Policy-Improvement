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
# low-coverage datasets (exact C*, method-free, scripts/heldout_coverage.py)
LOW_SETS = {"G2": 16000, "G3": 3600, "G4": 5964, "G5": 24000, "G6": 17920}
CAL_SETS = {k: LOW_SETS[k] for k in ("G2", "G3", "G4")}  # where method 12 runs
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


def majority(sets: dict[str, int], p: float) -> tuple[float, float]:
    """Pr(at least a majority of families above), Pr(at least a majority below), all families
    at true rate p and independent; a majority is more than half of the families."""
    probs = [family_class_probs(n, p) for n in sets.values()]
    need = len(probs) // 2 + 1
    # distribution of (number above, number below) by dynamic programming over families
    dist = {(0, 0): 1.0}
    for a, b in probs:
        new: dict[tuple[int, int], float] = {}
        for (i, j), q in dist.items():
            for key, w in (((i + 1, j), a), ((i, j + 1), b), ((i, j), 1 - a - b)):
                new[key] = new.get(key, 0.0) + q * w
        dist = new
    sup = sum(q for (i, _), q in dist.items() if i >= need)
    rej = sum(q for (_, j), q in dist.items() if j >= need)
    return sup, rej


def investigation_one(p: float) -> tuple[float, float]:
    """Investigation I on its five families: supported if at least 3 are above, rejected if at
    least 3 are below."""
    return majority(LOW_SETS, p)


def calibrated(p: float) -> tuple[float, float]:
    """Method 12 on the low-coverage sets of G2, G3 and G4: (Pr(supported: at least 2 below),
    Pr(rejected: at least 2 above))."""
    above, below = majority(CAL_SETS, p)
    return below, above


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
    grid = (0.05, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13)
    for title, fn in (("Investigation I, all five families at the same true miss rate",
                       investigation_one),
                      ("Method 12 (secondary decision), G2, G3 and G4 at the same true miss rate",
                       calibrated)):
        print(title)
        print("| True BMR | " + " | ".join(f"{p:.2f}" for p in grid) + " |")
        rows = [fn(p) for p in grid]
        print("| Pr(supported) | " + " | ".join(fmt(s) for s, _ in rows) + " |")
        print("| Pr(rejected) | " + " | ".join(fmt(r) for _, r in rows) + " |\n")
    print("One family alone, Pr(above) and Pr(below)")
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
