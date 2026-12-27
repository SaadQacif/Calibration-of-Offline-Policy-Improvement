"""Track B: Pi_b-SPIBB, its guarantee, and the reproduction of the paper's gridworld."""

import numpy as np
import pytest

from offcal.anchors import (
    GAMMA,
    sample_episodes,
    spibb_baseline_policy,
    spibb_gridworld,
    spibb_problem,
)
from offcal.benchmark import make_problem
from offcal.data import dataset_rng, sample_trajectories, transition_counts
from offcal.families import f1, f3
from offcal.mdp import uniform_policy
from offcal.trackb import SPIBB, discounted_values, mle_model, pi_b_spibb, spibb_zeta_term


def test_gridworld_reproduces_the_published_baseline_and_optimal_values():
    """Laroche et al. (2019), Section 3.1: baseline performance 0.4, optimal performance 0.6."""
    P, R = spibb_gridworld()
    pi_b = spibb_baseline_policy()
    v_b = discounted_values(P, R, pi_b, GAMMA)[0][0]
    v = np.zeros(25)
    for _ in range(3000):
        q = R + GAMMA * P @ v
        v = q.max(axis=1)
    assert round(v_b, 1) == 0.4 and round(v[0], 1) == 0.6
    assert v_b == pytest.approx(0.40225016, abs=1e-8)
    assert v[0] == pytest.approx(0.59774161, abs=1e-8)
    assert np.allclose(P[:24].sum(axis=2), 1.0) and P[24].sum() == 0.0


def test_spibb_limits():
    """Every pair bootstrapped: the baseline comes back. No pair bootstrapped: policy iteration
    in the model, i.e. its optimal policy."""
    P, R = spibb_gridworld()
    pi_b = spibb_baseline_policy()
    counts = np.full((25, 4), 1000.0)
    valid = np.ones((25, 4), bool)
    np.testing.assert_array_equal(pi_b_spibb(P, R, pi_b, valid, counts, 10_001, GAMMA), pi_b)
    pi = pi_b_spibb(P, R, pi_b, valid, counts, 0, GAMMA)
    assert discounted_values(P, R, pi, GAMMA)[0][0] == pytest.approx(0.59774161, abs=1e-8)


def test_spibb_never_loses_to_the_baseline_in_its_own_model():
    """Theorem 1: the policy is Pi_b-optimal in the model, so its model value is at least the
    baseline's, whatever the data."""
    P, R = spibb_gridworld()
    pi_b = spibb_baseline_policy()
    pr = spibb_problem(pi_b)
    rng = np.random.default_rng(0)
    for n in (10, 50, 200):
        counts = sample_episodes(P, pi_b, n, rng)
        for unseen in ("self_loop", "terminal"):
            Ph, Rh = mle_model(pr, counts, unseen)
            for nw in (5, 20):
                pi = pi_b_spibb(Ph, Rh, pi_b, pr.valid, counts.sum(axis=2), nw, GAMMA)
                assert (discounted_values(Ph, Rh, pi, GAMMA)[0][0]
                        >= discounted_values(Ph, Rh, pi_b, GAMMA)[0][0] - 1e-12)


def test_bootstrapped_pairs_keep_their_baseline_probability():
    m = f3()
    pr = make_problem(m, uniform_policy(m))
    d = sample_trajectories(m, uniform_policy(m), 5, dataset_rng(1))
    counts = transition_counts(d, m.n_states, m.n_actions)
    n_sa = counts.sum(axis=2)
    P, R = mle_model(pr, counts)
    for strict in (False, True):
        pi = pi_b_spibb(P, R, pr.pi_b, pr.valid, n_sa, 20, m.gamma, strict)
        boot = (n_sa <= 20) if strict else (n_sa < 20)
        np.testing.assert_array_equal(pi[boot], pr.pi_b[boot])
        np.testing.assert_allclose(pi.sum(axis=1), 1.0)


def test_zeta_term_follows_theorem_2():
    m = f1(0)
    pr = make_problem(m, uniform_policy(m))
    v_max = max(abs(pr.reward_lo), abs(pr.reward_hi)) / (1 - m.gamma)  # R_max / (1 - gamma)
    expect = 4 * v_max / (1 - m.gamma) * np.sqrt(
        2 / 20 * np.log(2 * 20 * 4 * 2.0**20 / 0.05))
    assert spibb_zeta_term(pr, 20, np.array([0.05]))[0] == pytest.approx(expect, rel=1e-12)


def test_spibb_method_returns_a_policy_and_bounds():
    m = f3()
    pr = make_problem(m, uniform_policy(m))
    d = sample_trajectories(m, uniform_policy(m), 200, dataset_rng(2))
    pi, lb = SPIBB(n_wedge=20).fit(pr, d, np.array([0.05, 0.2]), dataset_rng(3))
    np.testing.assert_allclose(pi.sum(axis=1), 1.0)
    assert lb.shape == (2,) and lb[0] <= lb[1]


def test_equal_q_actions_do_not_make_policy_iteration_cycle():
    """Two copies of the same action have equal Q up to rounding; the first stays chosen."""
    rng = np.random.default_rng(3)
    S = 6
    P1 = rng.dirichlet(np.ones(S), size=S)
    P = np.stack([P1, P1, rng.dirichlet(np.ones(S), size=S)], axis=1)
    R = np.repeat(rng.random((S, 1)), 3, axis=1)
    R[:, 2] -= 1.0
    pi_b = np.full((S, 3), 1 / 3)
    pi = pi_b_spibb(P, R, pi_b, np.ones((S, 3), bool), np.full((S, 3), 100), 20, 0.95)
    np.testing.assert_allclose(pi[:, 0], 1.0)


def test_bootstrapping_rule_at_a_count_equal_to_n_wedge():
    """A pair seen exactly N_wedge times is trusted under the paper's rule (bootstrapped only if
    N < N_wedge) and bootstrapped under the public code's rule (N <= N_wedge)."""
    S = 2
    P = np.zeros((S, 2, S))
    P[:, :, 1] = 1.0
    R = np.array([[0.0, 1.0], [0.0, 0.0]])
    pi_b = np.full((S, 2), 0.5)
    counts = np.array([[20, 20], [20, 20]])
    paper = pi_b_spibb(P, R, pi_b, np.ones((S, 2), bool), counts, 20, 0.9)
    code = pi_b_spibb(P, R, pi_b, np.ones((S, 2), bool), counts, 20, 0.9, strict=True)
    np.testing.assert_allclose(paper[0], [0.0, 1.0])
    np.testing.assert_allclose(code[0], [0.5, 0.5])
