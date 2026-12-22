import numpy as np
import pytest

from offcal.coverage import optimal_policy
from offcal.exact import policy_value, value_range
from offcal.families import chain, f1, f2, f3, gridworld, random_sparse


def test_f1_structure_and_reproducibility():
    m = f1(3)
    assert (m.n_states, m.n_actions, m.gamma, m.horizon) == (20, 4, 0.9, 50)
    assert np.all((m.P > 0).sum(axis=2) == 3)
    assert m.R.min() >= 0 and m.R.max() <= 1
    np.testing.assert_allclose(m.rho0, 1 / 20)
    np.testing.assert_array_equal(f1(3).P, m.P)
    assert not np.array_equal(f1(4).P, m.P)


def test_random_sparse_streams_and_reward_options():
    a = random_sparse(0, 10, 2, 2, stream=1)
    b = random_sparse(0, 10, 2, 2, stream=2)
    assert not np.array_equal(a.P, b.P)
    beta = random_sparse(0, 30, 3, 3, reward="beta25", stream=3)
    assert 0 < beta.R.min() and beta.R.max() < 1 and beta.R.mean() < 0.5  # Beta(2, 5) mean 2/7
    signed = random_sparse(0, 50, 5, 2, reward="uniform11", stream=6)
    assert signed.R.min() < 0 < signed.R.max()
    with pytest.raises(ValueError):
        random_sparse(0, 5, 2, 6)
    with pytest.raises(ValueError):
        random_sparse(0, 5, 2, 2, reward="normal")


def test_gridworld_slip_walls_and_terminals():
    m = f2()
    assert (m.n_states, m.n_actions) == (36, 4)
    # from the top-left corner, "right" (action 3): 0.9 right, 0.1/3 down, and up/left bump
    # into the border and stay, 2 * 0.1 / 3
    row = m.P[0, 3]
    assert row[1] == pytest.approx(0.9)
    assert row[6] == pytest.approx(0.1 / 3)
    assert row[0] == pytest.approx(0.2 / 3)
    goal, trap = 5 * 6 + 5, 1 * 6 + 3
    for t in (goal, trap):
        assert np.all(m.P[t, :, t] == 1) and np.all(m.R[t] == 0)
    # from the cell above the goal, "down" reaches the goal with 0.9 (+1); the "left" slip
    # (0.1 / 3) lands on the trap at (4, 4) (-1); "up" goes to an empty cell and "right" bumps
    # the border, both paying nothing
    above = 4 * 6 + 5
    assert m.R[above, 1] == pytest.approx(0.9 - 0.1 / 3)
    np.testing.assert_allclose(m.P.sum(axis=2), 1.0)


def test_gridworld_wall_blocks_and_step_cost():
    m = gridworld(3, goal=(2, 2), traps=(), slip=0.0, walls=frozenset({(0, 1)}),
                  step_reward=-0.01)
    assert m.P[0, 3, 0] == 1.0  # moving right into the wall stays put
    assert m.R[0, 3] == pytest.approx(-0.01)
    with pytest.raises(ValueError):
        gridworld(3, goal=(0, 0), traps=(), slip=0.1)


def test_chain_forward_is_optimal_and_hard_to_reach():
    m = f3()
    pi_star = optimal_policy(m)
    assert np.all(pi_star[:, 0] == 1.0)  # forward everywhere
    back = np.zeros_like(pi_star)
    back[:, 1] = 1.0
    assert policy_value(m, pi_star) > 5 * policy_value(m, back)
    lo, hi = value_range(m)
    assert hi >= policy_value(m, pi_star) - 1e-12
    with pytest.raises(ValueError):
        chain(1)


def test_families_have_nontrivial_value_ranges():
    for m in (f1(0), f2(), f3()):
        lo, hi = value_range(m)
        assert hi - lo > 0.1
