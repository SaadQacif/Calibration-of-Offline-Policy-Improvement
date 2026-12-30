import numpy as np
import pytest

from offcal.data import dataset_rng, sample_trajectories, transition_counts
from offcal.exact import greedy_policy, optimal_q_infinite, policy_value
from offcal.mdp import FiniteMDP
from offcal.posterior import (
    batched_policy_values,
    order_statistic_index,
    order_statistic_lower_bound,
    sample_posterior_kernels,
)

from .conftest import random_mdp, random_policy


def test_posterior_kernels_are_distributions_with_the_right_mean():
    counts = np.zeros((2, 2, 2))
    counts[0, 1] = [8, 2]
    k = sample_posterior_kernels(counts, 1.0, 40_000, dataset_rng(0))
    assert k.shape == (40_000, 2, 2, 2)
    np.testing.assert_allclose(k.sum(-1), 1.0, atol=1e-12)
    # Dirichlet(1 + [8, 2]) has mean [9, 3] / 12; Dirichlet(1, 1) has mean [1/2, 1/2]
    np.testing.assert_allclose(k[:, 0, 1].mean(0), [0.75, 0.25], atol=0.005)
    np.testing.assert_allclose(k[:, 1, 0].mean(0), [0.5, 0.5], atol=0.005)
    with pytest.raises(ValueError):
        sample_posterior_kernels(counts, 0.0, 10, dataset_rng(0))
    with pytest.raises(ValueError):
        sample_posterior_kernels(-counts - 1, 1.0, 10, dataset_rng(0))


def test_batched_values_equal_a_loop_of_exact_evaluations(seed):
    m = random_mdp(seed, invalid_frac=0.3)
    pi = random_policy(m, seed)
    kernels = sample_posterior_kernels(np.zeros(m.P.shape), 0.5, 25, dataset_rng(seed))
    batched = batched_policy_values(kernels, m, pi)
    loop = [policy_value(FiniteMDP(K, m.R, m.rho0, m.gamma, m.horizon, m.valid), pi)
            for K in kernels]
    np.testing.assert_allclose(batched, loop, atol=1e-12)


def test_order_statistic_index_and_bound():
    assert order_statistic_index(0.05, 1999) == 100
    assert order_statistic_index(0.05, 2000) == 100
    assert order_statistic_index(0.05, 18) == 0
    assert order_statistic_lower_bound(np.arange(10.0)[::-1], 0.3) == 2.0  # k = 3
    assert order_statistic_lower_bound(np.ones(5), 0.1) == float("-inf")  # k = 0
    with pytest.raises(ValueError):
        order_statistic_lower_bound(np.array([1.0, np.nan]), 0.5)


def test_proposition_2_holds_by_simulation():
    """Monte Carlo check of Lemma 1 and Proposition 2 in docs/derivations.md.

    MDPs are drawn from the same Dirichlet(1) prior the posterior uses; reward is 1 for being in
    state 1, so whether the data-chosen candidate beats the uniform behaviour policy is genuinely
    uncertain with n = 4 trajectories. The candidate is chosen on ALL the data (no splitting).
    M = 39 posterior draws and delta = 0.1 give k = 4 and k / (M + 1) = 0.1.

    Lemma 1: Pr(true improvement < L) = 0.1 exactly here (the posterior law of the improvement has
    no atoms), so it is tested two-sided. Proposition 2: false-improvement rate <= 0.1. The
    certification rate is checked too, so the test cannot pass by never certifying.
    """
    S, A, M, delta, reps = 3, 2, 39, 0.1, 6000
    R = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    rho0 = np.array([1.0, 0.0, 0.0])
    pi_b = np.full((S, A), 0.5)
    alpha0 = 1.0
    below = false_impr = certified = 0
    for r in range(reps):
        rng = dataset_rng(2026, r)
        m = FiniteMDP(rng.dirichlet(np.full(S, alpha0), size=(S, A)), R, rho0, 0.9, 3)
        N = transition_counts(sample_trajectories(m, pi_b, 4, rng), S, A)
        P_mean = (alpha0 + N) / (alpha0 + N).sum(-1, keepdims=True)
        m_hat = FiniteMDP(P_mean, R, rho0, 0.9, 3)
        pi_c = greedy_policy(m_hat, optimal_q_infinite(m_hat))
        kernels = sample_posterior_kernels(N, alpha0, M, rng)
        z = batched_policy_values(kernels, m, pi_c) - batched_policy_values(kernels, m, pi_b)
        lb = order_statistic_lower_bound(z, delta)
        z0 = policy_value(m, pi_c) - policy_value(m, pi_b)
        below += z0 < lb
        false_impr += (lb > 0) and (z0 <= 0)
        certified += lb > 0
    target = 4 / 40
    se = np.sqrt(target * (1 - target) / reps)
    assert abs(below / reps - target) < 4 * se
    assert false_impr / reps < target + 4 * se
    assert false_impr > 0 and 0.1 < certified / reps < 0.9


def test_order_statistic_index_is_exact_at_boundaries():
    import math
    from fractions import Fraction

    # a level just below a multiple of 1 / (M + 1) gives the rank below it
    below = math.nextafter(0.05, 0.0)
    assert Fraction(repr(below)) * 2000 < 100
    assert order_statistic_index(below, 1999) == 99
    assert order_statistic_index(math.nextafter(0.05, 1.0), 1999) == 100
    assert order_statistic_index(0.0499999999995, 1999) == 99
    # the largest level below 1 stays inside the sample
    top = math.nextafter(1.0, 0.0)
    for m in (1, 2, 19, 1999, 2000, 10**6):
        assert 0 <= order_statistic_index(top, m) <= m
        assert 0 <= order_statistic_index(5e-324, m) <= m
    # every level the study uses, against exact arithmetic, for every M up to 5000
    for d in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
        q = Fraction(repr(d))
        for m in range(1, 5001):
            assert order_statistic_index(d, m) == math.floor(q * (m + 1))
    with pytest.raises(ValueError):
        order_statistic_index(0.05, 0)
