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
