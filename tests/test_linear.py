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
