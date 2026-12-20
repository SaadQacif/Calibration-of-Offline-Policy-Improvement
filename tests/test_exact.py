"""Every exact quantity is checked against something computed a different way."""

import itertools

import numpy as np
import pytest

from offcal.exact import (
    concentrability,
    finite_horizon_q,
    finite_horizon_values,
    greedy_policy,
    infinite_horizon_values,
    occupancy,
    optimal_finite_horizon,
    optimal_q_infinite,
    policy_value,
    state_distributions,
    value_range,
)
from offcal.mdp import FiniteMDP, deterministic_policy, uniform_policy

from .conftest import random_mdp, random_policy

# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def two_state_chain(gamma: float, horizon: int) -> FiniteMDP:
    """s0 --a1--> s1 (absorbing, reward 1 per step); a0 stays in s0 with reward 0.

    Playing a1 at s0 earns 0 now and then 1 per step: J = sum_{t=1}^{H-1} gamma^t.
    """
    P = np.zeros((2, 2, 2))
    P[0, 0, 0] = 1.0
    P[0, 1, 1] = 1.0
    P[1, :, 1] = 1.0
    R = np.array([[0.0, 0.0], [1.0, 1.0]])
    return FiniteMDP(P, R, np.array([1.0, 0.0]), gamma, horizon)


@pytest.mark.parametrize("gamma, horizon", [(0.9, 1), (0.9, 5), (0.5, 30), (1.0, 7)])
def test_closed_form_chain(gamma, horizon):
    m = two_state_chain(gamma, horizon)
    go = deterministic_policy(m, np.array([1, 0]))
    stay = deterministic_policy(m, np.array([0, 0]))
    expected = sum(gamma**t for t in range(1, horizon))
    assert policy_value(m, go) == pytest.approx(expected, abs=1e-12)
    assert policy_value(m, stay) == 0.0
    # a coin flip at s0: geometric waiting time, summed exactly by brute force over paths
    half = np.array([[0.5, 0.5], [1.0, 0.0]])
    brute = sum(0.5 ** (k + 1) * sum(gamma**t for t in range(k + 1, horizon))
                for k in range(horizon))
    assert policy_value(m, half) == pytest.approx(brute, abs=1e-12)


def test_values_shape_and_zero_row(seed):
    m = random_mdp(seed)
    v = finite_horizon_values(m, uniform_policy(m))
    assert v.shape == (m.horizon + 1, m.n_states)
    np.testing.assert_array_equal(v[0], 0.0)


# ---------------------------------------------------------------------------
# Consistency identities
# ---------------------------------------------------------------------------


def test_bellman_consistency_between_q_and_v(seed):
    m = random_mdp(seed, invalid_frac=0.3)
    pi = random_policy(m, seed + 100)
    v = finite_horizon_values(m, pi)
    q = finite_horizon_q(m, pi)
    np.testing.assert_allclose(np.einsum("sa,ksa->ks", pi, q[1:]), v[1:], atol=1e-12)


def test_occupancy_is_a_distribution_and_recovers_value(seed):
    m = random_mdp(seed, invalid_frac=0.3)
    pi = random_policy(m, seed + 200)
    d = occupancy(m, pi)
    assert d.min() >= 0
    assert d.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(d[~m.valid] == 0)
    assert m.discount_mass * np.sum(d * m.R) == pytest.approx(policy_value(m, pi), abs=1e-12)


def test_state_distributions_are_distributions(seed):
    m = random_mdp(seed)
    dist = state_distributions(m, random_policy(m, seed))
    np.testing.assert_allclose(dist.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(dist[0], m.rho0)


@pytest.mark.parametrize("horizon", [1, 10, 200])
def test_finite_horizon_converges_to_infinite_horizon(seed, horizon):
    m = random_mdp(seed, gamma=0.9, horizon=horizon)
    pi = random_policy(m, seed)
    gap = np.abs(finite_horizon_values(m, pi)[-1] - infinite_horizon_values(m, pi))
    bound = m.gamma**horizon * np.abs(m.R).max() / (1 - m.gamma)
    assert np.all(gap <= bound + 1e-12)


def test_infinite_horizon_rejects_gamma_one():
    m = random_mdp(0, gamma=1.0)
    with pytest.raises(ValueError):
        infinite_horizon_values(m, uniform_policy(m))
    with pytest.raises(ValueError):
        optimal_q_infinite(m)


# ---------------------------------------------------------------------------
# Independent check by simulation
# ---------------------------------------------------------------------------


def simulate_returns(m: FiniteMDP, pi: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Plain Monte Carlo, written without any code from offcal.exact."""
    rng = np.random.default_rng(seed)
    s = rng.choice(m.n_states, size=n, p=m.rho0)
    g = np.zeros(n)
    cum_pi = np.cumsum(pi, axis=1)
    cum_p = np.cumsum(m.P, axis=2)
    for t in range(m.horizon):
        a = (rng.random(n)[:, None] > cum_pi[s]).sum(axis=1)
        a = np.minimum(a, m.n_actions - 1)
        g += m.gamma**t * m.R[s, a]
        s = np.minimum((rng.random(n)[:, None] > cum_p[s, a]).sum(axis=1), m.n_states - 1)
    return g


def test_monte_carlo_agrees_with_exact_value(seed):
    m = random_mdp(seed, horizon=15, invalid_frac=0.3)
    pi = random_policy(m, seed + 300)
    g = simulate_returns(m, pi, n=40_000, seed=seed)
    se = g.std(ddof=1) / np.sqrt(len(g))
    # fixed seeds make this deterministic; 5 standard errors leaves a wide margin
    assert abs(g.mean() - policy_value(m, pi)) < 5 * se


# ---------------------------------------------------------------------------
# Optimal values against brute force over deterministic policies
# ---------------------------------------------------------------------------


def all_deterministic(m: FiniteMDP):
    choices = [np.flatnonzero(m.valid[s]) for s in range(m.n_states)]
    for acts in itertools.product(*choices):
        yield deterministic_policy(m, np.array(acts))


@pytest.mark.parametrize("mdp_seed", [7, 8, 9])
@pytest.mark.parametrize("invalid_frac", [0.0, 0.4])
def test_finite_horizon_optimum_matches_nonstationary_brute_force(mdp_seed, invalid_frac):
    # H = 2: enumerate every pair (policy at t=0, policy at t=1) of deterministic rules.
    # Invalid actions must be excluded from both the max and the min.
    m = random_mdp(mdp_seed, n_states=3, n_actions=3, horizon=2, invalid_frac=invalid_frac)
    pols = list(all_deterministic(m))
    best, worst = -np.inf, np.inf
    for p0, p1 in itertools.product(pols, pols):
        v1 = (p1 * m.R).sum(axis=1)
        q0 = m.R + m.gamma * m.P @ v1
        val = m.rho0 @ (p0 * q0).sum(axis=1)
        best, worst = max(best, val), min(worst, val)
    lo, hi = value_range(m)
    assert hi == pytest.approx(best, abs=1e-12)
    assert lo == pytest.approx(worst, abs=1e-12)


def test_finite_horizon_optimum_bounds_every_stationary_policy(seed):
    m = random_mdp(seed, n_states=4, n_actions=3, horizon=6, invalid_frac=0.3)
    lo, hi = value_range(m)
    vals = [policy_value(m, p) for p in all_deterministic(m)]
    assert max(vals) <= hi + 1e-12
    assert min(vals) >= lo - 1e-12
    # a non-stationary optimum is never worse than the best stationary one
    np.testing.assert_array_less(
        optimal_finite_horizon(m, maximize=False)[-1] - 1e-12,
        optimal_finite_horizon(m, maximize=True)[-1] + 1e-12,
    )


def test_value_iteration_matches_best_stationary_policy(seed):
    m = random_mdp(seed, n_states=4, n_actions=3, gamma=0.8, invalid_frac=0.3)
    q = optimal_q_infinite(m)
    v_star = np.where(m.valid, q, -np.inf).max(axis=1)
    brute = np.max([infinite_horizon_values(m, p) for p in all_deterministic(m)], axis=0)
    np.testing.assert_allclose(v_star, brute, atol=1e-9)
    # the greedy policy of Q* attains V* in every state
    np.testing.assert_allclose(infinite_horizon_values(m, greedy_policy(m, q)), brute, atol=1e-9)


def test_greedy_policy_splits_ties_and_skips_invalid():
    m = random_mdp(0, n_states=2, n_actions=3)
    q = np.array([[1.0, 1.0, 0.0], [5.0, 2.0, 5.0]])
    pi = greedy_policy(m, q)
    np.testing.assert_allclose(pi, [[0.5, 0.5, 0.0], [0.5, 0.0, 0.5]])
    valid = np.array([[False, True, True], [True, True, True]])
    m2 = FiniteMDP(m.P, m.R, m.rho0, m.gamma, m.horizon, valid)
    np.testing.assert_allclose(greedy_policy(m2, q)[0], [0.0, 1.0, 0.0])


def test_greedy_policy_treats_floating_point_near_ties_as_ties():
    m = random_mdp(0, n_states=2, n_actions=3)
    q = np.array([[0.3, 0.1 + 0.2, -1.0], [1e6, 1e6 * (1 + 1e-12), 0.0]])  # 0.1 + 0.2 != 0.3
    pi = greedy_policy(m, q)
    np.testing.assert_allclose(pi, [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])
    # a real gap well above the tolerance is not a tie
    np.testing.assert_allclose(greedy_policy(m, np.array([[1.0, 1.001, 0], [0, 0, 1]]))[0],
                               [0.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# Concentrability
# ---------------------------------------------------------------------------


def test_concentrability_known_values():
    d_t = np.array([[0.5, 0.0], [0.5, 0.0]])
    d_d = np.array([[0.25, 0.25], [0.05, 0.45]])
    assert concentrability(d_t, d_d) == pytest.approx(10.0)
    assert concentrability(d_t, d_t) == pytest.approx(1.0)
    assert concentrability(d_t, np.array([[1.0, 0.0], [0.0, 0.0]])) == np.inf
    with pytest.raises(ValueError):
        concentrability(np.zeros((2, 2)), d_d)
    with pytest.raises(ValueError):
        concentrability(d_t, d_d[:1])


def test_concentrability_falls_as_behaviour_gets_more_uniform(seed):
    # Sanity check on these seeded instances, not a theorem: mixing in uniform actions
    # should not make a poor behaviour policy cover the optimal one worse.
    from offcal.mdp import mixture_policy

    m = random_mdp(seed, gamma=0.9, horizon=30)
    pi_star = greedy_policy(m, optimal_q_infinite(m))
    d_star = occupancy(m, pi_star)
    worst = np.zeros((m.n_states, m.n_actions))
    worst[np.arange(m.n_states), np.argmin(m.R, axis=1)] = 1.0
    cs = [concentrability(d_star, occupancy(m, mixture_policy(m, worst, eps)))
          for eps in (0.05, 0.2, 0.5, 1.0)]
    assert all(np.isfinite(cs))
    assert cs[0] >= cs[-1]
    assert cs[0] >= 1.0
