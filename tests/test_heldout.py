"""Held-out families: structure and exact values only. No certification code is imported here
(preregistration §4.2: no method runs on held-out families before the freeze)."""

import numpy as np
import pytest

from offcal.coverage import optimal_policy
from offcal.exact import optimal_q_finite, optimal_q_infinite, policy_value, value_range
from offcal.heldout import g2, g3, g4, g5, g6, river_swim
from offcal.mdp import uniform_policy
from offcal.tictactoe import tictactoe_mdp


def test_river_swim_dynamics_and_optimal_policy():
    m = g2()
    assert (m.n_states, m.n_actions) == (6, 2)
    np.testing.assert_allclose(m.P[0, 1, [0, 1]], [0.6, 0.4])
    np.testing.assert_allclose(m.P[3, 1, [2, 3, 4]], [0.05, 0.6, 0.35])
    np.testing.assert_allclose(m.P[5, 1, [4, 5]], [0.4, 0.6])
    assert m.P[3, 0, 2] == 1.0 and m.P[0, 0, 0] == 1.0
    assert m.R[0, 0] == 0.005 and m.R[5, 1] == 1.0
    assert np.all(optimal_policy(m)[:, 1] == 1.0)  # swimming right everywhere is optimal
    assert policy_value(m, optimal_policy(m)) > 10 * policy_value(m, uniform_policy(m))
    with pytest.raises(ValueError):
        river_swim(2)


def test_two_room_gridworld_wall_and_door():
    m = g5()
    assert (m.n_states, m.n_actions) == (64, 4)
    right = 3
    # with slip 0.2 the intended move happens with probability 0.8
    assert m.P[4 * 8 + 3, right, 4 * 8 + 4] == pytest.approx(0.8)  # through the door
    assert m.P[2 * 8 + 3, right, 2 * 8 + 4] == 0.0  # wall cell is never entered
    assert m.P[2 * 8 + 3, right, 2 * 8 + 3] == pytest.approx(0.8)  # bumps the wall, stays put
    assert m.entry_reward[7 * 8 + 7] == 1.0
    assert m.R[0, right] == pytest.approx(-0.01)  # step cost
    lo, hi = value_range(m)
    assert hi > 0 > policy_value(m, uniform_policy(m))


@pytest.mark.parametrize("make, shape, k", [(g3, (30, 3), 3), (g6, (50, 5), 2)])
def test_random_sparse_held_out_families(make, shape, k):
    m = make(0)
    assert (m.n_states, m.n_actions) == shape
    assert np.all((m.P > 0).sum(axis=2) == k)
    np.testing.assert_array_equal(make(0).P, m.P)
    assert not np.array_equal(make(1).P, m.P)


def test_held_out_streams_differ_from_development():
    from offcal.families import f1

    assert not np.array_equal(g3(0).R[:20, :3], f1(0).R[:20, :3])
    assert g3(0).R.min() > 0 and g3(0).R.max() < 1  # Beta(2, 5)
    assert g6(0).R.min() < 0 < g6(0).R.max()  # U[-1, 1]


def test_prior_matched_family_is_dense():
    m = g4(0)
    assert (m.n_states, m.n_actions) == (15, 3)
    assert np.all(m.P > 0)
    np.testing.assert_allclose(m.rho0, 1 / 15)
    assert not np.array_equal(g4(1).P, m.P)


def test_finite_horizon_q_equals_stationary_q_on_long_horizons():
    # gamma < 1 and a long horizon: Q with H steps to go tends to the discounted Q*
    m = g2()
    from offcal.mdp import FiniteMDP

    long = FiniteMDP(m.P, m.R, m.rho0, m.gamma, 400)
    np.testing.assert_allclose(optimal_q_finite(long), optimal_q_infinite(m), atol=1e-12)


def test_tictactoe_optimal_policy_uses_episodic_q():
    m = tictactoe_mdp()
    pi = optimal_policy(m)  # gamma = 1: Q with H steps to go
    assert policy_value(m, pi) == pytest.approx(191 / 192, abs=1e-14)


# ---- G7 pipe network ----

def _simulate_pipe_step(pressures, u, rng):
    """Direct simulation of one step, written from the preregistration text, independently of
    offcal.heldout's enumeration. Returns (pressures, served) or "burst"."""
    p = list(pressures)
    p[0] = min(p[0] + u, 4)
    if any(x == 4 and rng.random() < 0.3 for x in p):
        return "burst"
    moves = [p[j] > p[j + 1] and rng.random() < 0.7 for j in range(2)]
    for j, moved in enumerate(moves):
        if moved:
            p[j] -= 1
            p[j + 1] += 1
    served = 0
    if p[2] >= 1 and rng.random() < 0.6:
        p[2] -= 1
        served = 1
    return tuple(p), served


def test_pipe_network_structure():
    from offcal.heldout import g7, pipe_state_index

    m = g7()
    assert (m.n_states, m.n_actions) == (251, 3)
    burst = 250
    assert np.all(m.P[burst, :, burst] == 1.0) and np.all(m.R[burst] == 0.0)
    assert m.entry_reward[burst] == -5.0
    assert m.entry_reward[pipe_state_index((2, 0, 1), 1)] == 1.0
    assert m.rho0[pipe_state_index((0, 0, 0), 0)] == 1.0
    # by hand: from (0, 0, 0) pumping 2 gives (2, 0, 0); the first pipe carries a unit w.p. 0.7;
    # junction 3 stays empty, so nobody is served and nothing can burst
    s = pipe_state_index((0, 0, 0), 0)
    row = m.P[s, 2]
    assert row[pipe_state_index((1, 1, 0), 0)] == pytest.approx(0.7)
    assert row[pipe_state_index((2, 0, 0), 0)] == pytest.approx(0.3)
    assert m.R[s, 2] == pytest.approx(-0.2)
    # two junctions at full pressure burst with probability 1 - 0.7^2
    assert m.P[pipe_state_index((4, 4, 0), 1), 0, burst] == pytest.approx(1 - 0.7**2)
    # the served flag does not change the dynamics
    np.testing.assert_array_equal(m.P[pipe_state_index((3, 2, 1), 0)],
                                  m.P[pipe_state_index((3, 2, 1), 1)])


def test_pipe_network_matches_direct_simulation():
    from offcal.heldout import g7, pipe_state_index

    m = g7()
    rng = np.random.default_rng(7)
    n = 40_000
    for pressures, u in [((0, 0, 0), 2), ((3, 1, 2), 1), ((4, 3, 0), 0), ((2, 2, 1), 2),
                         ((1, 0, 4), 1)]:
        counts = np.zeros(m.n_states)
        for _ in range(n):
            out = _simulate_pipe_step(pressures, u, rng)
            counts[250 if out == "burst" else pipe_state_index(*out)] += 1
        p = m.P[pipe_state_index(pressures, 0), u]
        assert set(np.flatnonzero(counts)) <= set(np.flatnonzero(p))
        se = np.sqrt(p * (1 - p) / n)
        assert np.all(np.abs(counts / n - p) <= 5 * se + 1e-12), pressures


def test_pipe_network_values_and_realised_rewards():
    from offcal.data import dataset_rng, sample_trajectories
    from offcal.heldout import g7

    m = g7()
    pi_star = optimal_policy(m)
    j_star, j_unif = policy_value(m, pi_star), policy_value(m, uniform_policy(m))
    assert j_star > 0 > j_unif  # uniform pumping bursts the pipe too often
    assert len(set(pi_star.argmax(axis=1)[:250])) >= 2  # the best setting depends on pressure
    d = sample_trajectories(m, uniform_policy(m), 20_000, dataset_rng(11))
    r = d.rewards.ravel()
    allowed = {-0.1 * u + v for u in (0, 1, 2) for v in (0.0, 1.0, -5.0)}
    assert all(any(abs(x - a) < 1e-12 for a in allowed) for x in np.unique(r))
    g = d.returns()
    assert abs(g.mean() - j_unif) < 5 * g.std(ddof=1) / np.sqrt(d.n)


def test_pipe_network_expected_reward_identity():
    """R(s, a) = -0.1 u + E[entry reward of s'] in every non-burst state."""
    from offcal.heldout import g7

    m = g7()
    pump = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(m.R[:250] - m.expect(m.entry_reward)[:250],
                               np.broadcast_to(-0.1 * pump, (250, 3)), atol=1e-12)
