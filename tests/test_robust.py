"""Method 10, the robust-model bound."""

import numpy as np
import pytest
from scipy.optimize import linprog

from offcal.benchmark import make_problem
from offcal.certifiers import RobustModelBound, l1_worst_expectation, weissman_radius
from offcal.data import dataset_rng, sample_trajectories
from offcal.exact import policy_value
from offcal.families import f2, f3
from offcal.mdp import FiniteMDP, mixture_policy, uniform_policy


def lp_worst(p_hat, radius, w):
    """Reference: the same problem as a linear programme in (p, t), t >= |p - p_hat|."""
    S = p_hat.size
    c = np.concatenate([w, np.zeros(S)])
    A_ub = np.block([[np.eye(S), -np.eye(S)], [-np.eye(S), -np.eye(S)],
                     [np.zeros((1, S)), np.ones((1, S))]])
    b_ub = np.concatenate([p_hat, -p_hat, [radius]])
    A_eq = np.concatenate([np.ones(S), np.zeros(S)])[None]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (2 * S), method="highs")
    return res.fun


def test_worst_case_expectation_matches_a_linear_programme():
    rng = np.random.default_rng(0)
    for _ in range(200):
        S = int(rng.integers(2, 8))
        p_hat = rng.dirichlet(np.ones(S) * rng.choice([0.2, 1, 5]))
        w = rng.normal(size=S) * 3
        radius = float(rng.choice([0.0, 0.05, 0.3, 1.0, 1.9, 2.0]))
        assert l1_worst_expectation(p_hat, np.array(radius), w) == pytest.approx(
            lp_worst(p_hat, radius, w), abs=1e-9)


def test_radius_follows_the_union_bound():
    r = weissman_radius(np.array([[0, 1, 100]]), 10, 4, 0.05, 1000)
    expect = np.sqrt(2 / 100 * (np.log(10 * 4 * 1000 / 0.05) + 10 * np.log(2)))
    assert r[0, 0] == 2.0 and r[0, 1] == 2.0 and r[0, 2] == pytest.approx(expect)


def test_robust_values_bracket_the_true_values_with_the_true_kernel_inside():
    """With radius 0 around the true kernel the bounds are the exact values; with any radius
    around it they bracket them."""
    m = f2()
    pr = make_problem(m, uniform_policy(m))
    pi = mixture_policy(m, np.eye(4)[np.zeros(36, int)], 0.5)
    u = m.entry_reward
    for radius in (0.0, 0.2):
        r = np.full((36, 4), radius)
        lo = RobustModelBound._robust_value(pr, m.P, r, u, pi, True)
        hi = RobustModelBound._robust_value(pr, m.P, r, u, pi, False)
        j = policy_value(m, pi)
        if radius == 0.0:
            assert lo == pytest.approx(j, abs=1e-12) and hi == pytest.approx(j, abs=1e-12)
        else:
            assert lo < j < hi


def test_bound_is_valid_on_a_small_problem():
    base = f3()
    m = FiniteMDP(base.P, base.R, base.rho0, base.gamma, 6)
    pi_b = uniform_policy(m)
    pi_c = np.tile([1.0, 0.0], (m.n_states, 1))
    pr = make_problem(m, pi_b)
    true = policy_value(m, pi_c) - policy_value(m, pi_b)
    misses = 0
    for r in range(300):
        d = sample_trajectories(m, pi_b, 200, dataset_rng(9, r))
        misses += RobustModelBound().lower_bounds(pr, d, d, pi_c, np.array([0.05]), None)[0] > true
    assert misses == 0
