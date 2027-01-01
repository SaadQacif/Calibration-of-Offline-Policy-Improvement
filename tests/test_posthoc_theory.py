"""Checks of the results added in docs/derivations.md, Sections 1.6, 3.4 and 8."""

import numpy as np
import pytest
from scipy.stats import binom, norm

from offcal.coverage import optimal_policy
from offcal.exact import greedy_policy, optimal_q_finite, policy_value
from offcal.mdp import FiniteMDP

# ---- Section 1.6: the discounted-Q reference policy is not the maximiser of J_H ----


def _two_state(horizon: int) -> FiniteMDP:
    """State 0: action 0 pays 0.6 and stays; action 1 pays 0 and moves to state 1, which pays 1
    under both actions and is absorbing."""
    P = np.zeros((2, 2, 2))
    P[0, 0, 0] = 1.0
    P[0, 1, 1] = 1.0
    P[1, :, 1] = 1.0
    R = np.array([[0.6, 0.0], [1.0, 1.0]])
    return FiniteMDP(P, R, np.array([1.0, 0.0]), 0.9, horizon, name="two-state")


def test_reference_policy_differs_from_the_finite_horizon_optimum():
    mdp = _two_state(horizon=2)
    pi_star = optimal_policy(mdp)  # greedy for the discounted infinite-horizon Q*
    pi_h = greedy_policy(mdp, optimal_q_finite(mdp))  # greedy for H steps to go
    assert pi_star[0, 1] == 1.0 and pi_h[0, 0] == 1.0
    # J_2(pi*) = 0 + 0.9 * 1 = 0.9 < J_2(pi_H) = 0.6 + 0.9 * 0.6 = 1.14
    assert policy_value(mdp, pi_star) == pytest.approx(0.9)
    assert policy_value(mdp, pi_h) == pytest.approx(1.14)


def test_the_two_agree_once_the_horizon_is_long():
    mdp = _two_state(horizon=50)
    pi_h = greedy_policy(mdp, optimal_q_finite(mdp))
    assert pi_h[0, 1] == 1.0 and optimal_policy(mdp)[0, 1] == 1.0


# ---- Section 1.6: closed forms behind Proposition 7 (non-constancy in the matched arm) ----


def test_improvement_at_the_two_vertex_kernels_has_the_stated_closed_form():
    rng = np.random.default_rng(0)
    S, A, gamma, H = 5, 3, 0.9, 7
    R = rng.uniform(size=(S, A))
    rho0 = np.full(S, 1.0 / S)
    pi_b = rng.dirichlet(np.ones(A), size=S)
    pi_c = np.eye(A)[rng.integers(0, A, S)]
    g = ((pi_c - pi_b) * R).sum(axis=1)
    c_h = sum(gamma**t for t in range(H))

    def delta(P):
        m = FiniteMDP(P, R, rho0, gamma, H)
        return policy_value(m, pi_c) - policy_value(m, pi_b)

    loops = np.zeros((S, A, S))
    for s in range(S):
        loops[s, :, s] = 1.0
    assert delta(loops) == pytest.approx(c_h * rho0 @ g)
    for star in range(S):
        sink = np.zeros((S, A, S))
        sink[:, :, star] = 1.0
        assert delta(sink) == pytest.approx(rho0 @ g + gamma * (c_h - 1.0) / gamma * g[star])
    assert np.ptp(g) > 0  # so the improvement is not constant in the kernel


# ---- Section 3.4: variance inflation cannot fix a zero spread ----


def test_inflation_cannot_push_the_miss_rate_below_the_zero_spread_mass():
    rng = np.random.default_rng(1)
    n, p0, z = 400_000, 0.08, norm.ppf(0.95)
    gap = rng.uniform(size=n) < p0  # all members share the same gap: spread 0, error b > 0
    a = np.where(gap, 0.5, rng.normal(size=n))
    s = np.where(gap, 0.0, np.sqrt(rng.chisquare(9, size=n) / 9))
    rates = [np.mean(a > c * z * s) for c in (1, 2, 4, 8, 16)]
    assert all(x >= y for x, y in zip(rates, rates[1:], strict=False))
    assert rates[-1] == pytest.approx(p0, abs=4 * np.sqrt(p0 / n))
    assert min(rates) > 0.05  # above delta for every inflation


# ---- Section 8: partial conjunction under composite nulls ----


def _classify_below(k, n, tau=0.10):
    """Upper end of the 95% Clopper-Pearson interval below tau."""
    from scipy.stats import beta
    hi = np.where(k == n, 1.0, beta.ppf(0.975, k + 1, n - k))
    return hi < tau


def test_majority_rule_can_exceed_its_equal_rate_error_under_a_composite_null():
    # two families far below 0.10 and three at 0.10: at most 2 below, so 'at least 3 below' is
    # false; the majority rule errs when any of the three is classified below
    rng = np.random.default_rng(2)
    n, reps = 5000, 200_000
    k = rng.binomial(n, 0.10, size=(reps, 3))
    wrong = _classify_below(k, n).any(axis=1)
    exact_per_family = binom.cdf(np.arange(n + 1), n, 0.10)[
        np.argmax(~_classify_below(np.arange(n + 1), n)) - 1]
    assert wrong.mean() == pytest.approx(1 - (1 - exact_per_family) ** 3, abs=0.003)
    assert wrong.mean() > 0.05


def test_partial_conjunction_keeps_its_level_under_the_same_composite_null():
    rng = np.random.default_rng(3)
    n, reps, alpha = 5000, 200_000, 0.05
    k_null = rng.binomial(n, 0.10, size=(reps, 3))
    p_null = np.where(k_null <= n * 0.10 - 1, binom.cdf(k_null, n, 0.10), 1.0)
    p_alt = np.zeros((reps, 2))  # the two families far below give p-values near 0
    ps = np.sort(np.concatenate([p_alt, p_null], axis=1), axis=1)
    reject = (5 - 3 + 1) * ps[:, 2] <= alpha
    assert reject.mean() <= alpha + 3 * np.sqrt(alpha / reps)
