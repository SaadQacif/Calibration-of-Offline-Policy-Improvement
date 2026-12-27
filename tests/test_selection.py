"""Proposition 3 (docs/derivations.md, section 2): the miss rate of a pointwise-valid bound
applied to a candidate chosen on the same data, checked by exact enumeration of every dataset.

The test problem is a one-step tabular MDP (H = 1) with K actions whose rewards are Bernoulli;
each action is tried n times (a stratified design, so the per-action errors are independent).
The candidate set is the K deterministic policies, the baseline value b is known, Delta_k =
mu_k - b, and L_k is the one-sided Clopper-Pearson lower bound on mu_k minus b, which is valid
pointwise. Every outcome (x_1, ..., x_K) in {0, ..., n}^K is enumerated with its exact
probability, so every rate below is exact up to floating point.
"""

import itertools

import numpy as np
import pytest
from scipy import stats

DELTA = 0.05


def cp_lower(x: np.ndarray, n: int, delta: float) -> np.ndarray:
    """One-sided Clopper-Pearson lower bound: the delta quantile of Beta(x, n - x + 1)."""
    x = np.asarray(x)
    out = np.zeros(x.shape)
    pos = x > 0
    out[pos] = stats.beta.ppf(delta, x[pos], n - x[pos] + 1)
    return out


def enumerate_outcomes(mu, n):
    """All outcome vectors with their probabilities (independent Binomial(n, mu_k))."""
    K = len(mu)
    pmf = [stats.binom.pmf(np.arange(n + 1), n, m) for m in mu]
    for xs in itertools.product(range(n + 1), repeat=K):
        yield np.array(xs), float(np.prod([pmf[k][x] for k, x in enumerate(xs)]))


def selected_miss_rate(mu, n, delta=DELTA):
    """Exact Pr(L_hat > Delta_hat) when the candidate with the largest bound is certified
    (ties to the first)."""
    mu = np.asarray(mu)
    lb_table = cp_lower(np.arange(n + 1), n, delta)
    total = 0.0
    for xs, p in enumerate_outcomes(mu, n):
        lb = lb_table[xs]
        k = int(np.argmax(lb))
        total += p * (lb[k] > mu[k])
    return total


def pointwise_excess(mu_k, n, t, delta=DELTA):
    """q_k(t) = Pr(L_k - Delta_k > t), exactly."""
    lb = cp_lower(np.arange(n + 1), n, delta)
    return float(stats.binom.pmf(np.arange(n + 1), n, mu_k)[lb - mu_k > t].sum())


@pytest.mark.parametrize("K", [1, 2, 3, 4])
def test_equal_improvements_attain_the_product_formula_exactly(K):
    """Part (c): with equal Delta_k the selected miss rate is 1 - prod(1 - q_k(0))."""
    n, mu = 12, 0.4
    q = pointwise_excess(mu, n, 0.0)
    assert q <= DELTA  # each bound is valid on its own
    exact = selected_miss_rate([mu] * K, n)
    assert exact == pytest.approx(1 - (1 - q) ** K, rel=1e-10, abs=1e-14)
    if K > 1:
        assert exact > DELTA or q * K <= DELTA  # selection can break the level


def test_selection_breaks_the_level_and_the_union_bound_is_the_right_order():
    n, mu, K = 12, 0.4, 4
    q = pointwise_excess(mu, n, 0.0)
    exact = selected_miss_rate([mu] * K, n)
    assert q <= DELTA < exact <= K * q  # valid pointwise, invalid after selection, within (a)
    assert exact >= 0.8 * K * q  # the union bound is nearly attained


@pytest.mark.parametrize("mu", [(0.30, 0.35, 0.40), (0.2, 0.5, 0.45), (0.6, 0.62, 0.58, 0.61)])
def test_unequal_improvements_lie_between_the_two_bounds(mu):
    """Parts (a) and (b): 1 - prod(1 - q_k(s)) <= miss <= sum q_k(0), s the spread of Delta."""
    n = 10
    s = max(mu) - min(mu)
    exact = selected_miss_rate(mu, n)
    lower = 1 - np.prod([1 - pointwise_excess(m, n, s) for m in mu])
    upper = sum(pointwise_excess(m, n, 0.0) for m in mu)
    assert lower - 1e-12 <= exact <= upper + 1e-12


def test_splitting_restores_the_level():
    """Corollary 3: the candidate is chosen on the first n1 tries of each action (largest
    empirical mean) and certified on the other n2; the selected miss rate is at most delta."""
    mu, n1, n2 = (0.4, 0.4, 0.4), 6, 10
    lb_table = cp_lower(np.arange(n2 + 1), n2, DELTA)
    first = [stats.binom.pmf(np.arange(n1 + 1), n1, m) for m in mu]
    second = [stats.binom.pmf(np.arange(n2 + 1), n2, m) for m in mu]
    total = 0.0
    for xs in itertools.product(range(n1 + 1), repeat=len(mu)):
        p1 = np.prod([first[k][x] for k, x in enumerate(xs)])
        k = int(np.argmax(xs))
        total += p1 * second[k][lb_table > mu[k]].sum()
    assert total == pytest.approx(pointwise_excess(0.4, n2, 0.0), rel=1e-10)
    assert total <= DELTA
