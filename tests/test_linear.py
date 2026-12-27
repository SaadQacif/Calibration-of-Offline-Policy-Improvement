"""Family L1 and method 13 (preregistration §5a)."""

import numpy as np
import pytest

from offcal.benchmark import make_problem
from offcal.coverage import behaviour_policy, reference_policy
from offcal.data import dataset_rng, sample_trajectories
from offcal.exact import occupancy, policy_value
from offcal.linear import BootstrapFQE, fqe_values, l1, linear_mdp
from offcal.mdp import uniform_policy


def test_l1_is_a_valid_linear_mdp_and_reproducible():
    m = l1(0)
    assert m.n_states == 60 and m.n_actions == 4 and m.features.shape == (60, 4, 6)
    np.testing.assert_allclose(m.P.sum(axis=2), 1.0, atol=1e-12)
    np.testing.assert_array_equal(m.P, l1(0).P)
    assert not np.array_equal(m.P, l1(1).P)
    # P lies in the span of the features: P = phi mu for some mu (rank d)
    phi = m.features.reshape(-1, 6)
    mu, *_ = np.linalg.lstsq(phi, m.P.reshape(-1, 60), rcond=None)
    np.testing.assert_allclose(phi @ mu, m.P.reshape(-1, 60), atol=1e-10)
    theta, *_ = np.linalg.lstsq(phi, m.R.ravel(), rcond=None)
    np.testing.assert_allclose(phi @ theta, m.R.ravel(), atol=1e-12)


def test_problem_carries_the_features_and_nothing_of_mu_or_theta():
    m = l1(2)
    pr = make_problem(m, uniform_policy(m))
    np.testing.assert_array_equal(pr.features, m.features)
    assert make_problem(m.__class__.__mro__[1](m.P, m.R, m.rho0, m.gamma, m.horizon),
                        uniform_policy(m)).features is None


@pytest.mark.parametrize("seed", range(3))
def test_fqe_is_exact_on_population_statistics(seed):
    """Regressing on every (s, a) pair with the exact expected reward and next feature (the
    population limit) recovers the exact value: the linear MDP makes the regression well
    specified."""
    m = linear_mdp(seed, n_states=12, n_actions=3, dim=4, horizon=20)
    pi_b = uniform_policy(m)
    rng = np.random.default_rng(seed)
    pi_c = rng.dirichlet(np.ones(3), size=12)
    w = occupancy(m, pi_b).ravel() + 1e-3  # any positive weights
    x = m.features.reshape(-1, 4)
    A = np.einsum("n,ni,nj->ij", w, x, x)
    c = np.einsum("n,ni,n->i", w, x, m.R.ravel())
    D = []
    for pi in (pi_c, pi_b):
        psi_next = np.einsum("sa,sad->sd", pi, m.features)  # E over a' at each s'
        e_psi = m.P.reshape(-1, 12) @ psi_next  # expected next feature per (s, a)
        D.append(np.einsum("n,ni,nj->ij", w, x, e_psi))
    jc, jb = fqe_values(m.features, m.rho0, m.gamma, m.horizon, [pi_c, pi_b], A, c, D, 0.0)
    assert jc == pytest.approx(policy_value(m, pi_c), abs=1e-9)
    assert jb == pytest.approx(policy_value(m, pi_b), abs=1e-9)


def test_bootstrap_fqe_bounds_are_ordered_and_close_to_truth_with_much_data():
    m = l1(0)
    pi_ref = reference_policy(m)[0]
    pi_b = behaviour_policy(pi_ref, m, 1.0)
    pr = make_problem(m, pi_b)
    pi_c = np.eye(4)[m.R.argmax(axis=1)]
    truth = policy_value(m, pi_c) - policy_value(m, pi_b)
    data = sample_trajectories(m, pi_b, 2000, dataset_rng(5, 0))
    lb = BootstrapFQE().lower_bounds(pr, data, data, pi_c, np.array([0.01, 0.05, 0.2]),
                                     np.random.default_rng(0))
    assert np.all(np.diff(lb) >= 0)
    assert abs(lb[2] - truth) < 0.05 * abs(truth) + 0.05


def test_bootstrap_fqe_refuses_a_family_without_features():
    from offcal.families import f3

    m = f3()
    pr = make_problem(m, uniform_policy(m))
    data = sample_trajectories(m, uniform_policy(m), 20, dataset_rng(1, 0))
    with pytest.raises(ValueError, match="features"):
        BootstrapFQE().lower_bounds(pr, data, data, uniform_policy(m), np.array([0.05]),
                                    np.random.default_rng(0))


def test_fqe_matches_a_direct_regression_on_the_transitions():
    """Reference implementation: ridge regression on the raw transitions, step by step with
    numpy's least squares, agrees with the summed-statistics form to rounding."""
    from offcal.linear import fqe_statistics

    m = linear_mdp(4, n_states=10, n_actions=3, dim=4, horizon=15)
    pi_b = uniform_policy(m)
    pi_c = np.random.default_rng(0).dirichlet(np.ones(3), size=10)
    data = sample_trajectories(m, pi_b, 60, dataset_rng(9, 0))
    phi = m.features
    s, a, s2 = data.states[:, :-1].ravel(), data.actions.ravel(), data.states[:, 1:].ravel()
    x, r = phi[s, a], data.rewards.ravel()
    ridge = 0.3
    xr = np.vstack([x, np.sqrt(ridge) * np.eye(4)])
    direct = []
    for pi in (pi_c, pi_b):
        w = np.zeros(4)
        for _ in range(m.horizon):
            y = r + m.gamma * np.einsum("na,nad,d->n", pi[s2], phi[s2], w)
            w = np.linalg.lstsq(xr, np.concatenate([y, np.zeros(4)]), rcond=None)[0]
        direct.append(m.rho0 @ np.einsum("sa,sad,d->s", pi, phi, w))
    A, c, D = fqe_statistics(phi, data, [pi_c, pi_b])
    ours = fqe_values(phi, m.rho0, m.gamma, m.horizon, [pi_c, pi_b], A.sum(0), c.sum(0),
                      [Dp.sum(0) for Dp in D], ridge)
    np.testing.assert_allclose(ours, direct, rtol=1e-9, atol=1e-10)


def test_bootstrap_fqe_miss_rate_on_a_known_problem():
    """Known-truth validity (preregistration §8a): a fixed candidate on a small linear MDP, 300
    datasets of 100 trajectories; the percentile bootstrap is asymptotic, so its miss rate at
    0.05 is checked to lie in a band around 0.05, not below it."""
    m = linear_mdp(5, n_states=10, n_actions=3, dim=3, horizon=10)
    pi_b = uniform_policy(m)
    pr = make_problem(m, pi_b)
    pi_c = np.eye(3)[m.R.argmax(axis=1)]
    truth = policy_value(m, pi_c) - policy_value(m, pi_b)
    method = BootstrapFQE()
    misses = 0
    for r in range(300):
        data = sample_trajectories(m, pi_b, 100, dataset_rng(11, r))
        lb = method.lower_bounds(pr, data, data, pi_c, np.array([0.05]), dataset_rng(12, r))
        misses += lb[0] > truth
    assert 0.02 <= misses / 300 <= 0.10
