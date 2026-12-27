"""Methods 11 and 12 (preregistration §5a)."""

import numpy as np
import pytest

from offcal.benchmark import make_problem
from offcal.constructive import (
    LEVELS,
    SimulationCalibratedEnsemble,
    UniformRobustCertificate,
    calibrated_levels,
    robust_greedy_policy,
)
from offcal.data import dataset_rng, sample_trajectories
from offcal.exact import policy_value
from offcal.families import f3
from offcal.mdp import FiniteMDP, uniform_policy
from tests.conftest import random_mdp


def h_step_greedy(mdp, horizon):
    """Greedy policy (ties uniform) for the optimal Q with H steps to go, by brute backward
    induction written out here independently."""
    v = np.zeros(mdp.n_states)
    for _ in range(horizon):
        q = mdp.R + mdp.gamma * mdp.P @ v
        v = q.max(axis=1)
    best = q.max(axis=1, keepdims=True)
    ties = q >= best - 1e-9 * np.maximum(1.0, np.abs(best))
    return ties / ties.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("s", range(5))
def test_robust_greedy_with_zero_radius_is_the_h_step_greedy_policy(s):
    m = random_mdp(s, n_states=6, n_actions=3)
    pr = make_problem(m, uniform_policy(m))
    pi = robust_greedy_policy(pr, np.asarray(m.P), np.zeros((6, 3)))
    np.testing.assert_allclose(pi, h_step_greedy(m, m.horizon), atol=1e-12)


def test_robust_greedy_avoids_an_uncertain_action():
    """Two actions with the same estimated value; the one seen less often is worse in the
    worst case, so the robust policy picks the other."""
    P = np.zeros((3, 2, 3))
    P[0, :, 1] = 0.5
    P[0, :, 2] = 0.5
    P[1:, :, 1:] = np.eye(2)[:, None, :]
    R = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    m = FiniteMDP(P, R, np.array([1.0, 0, 0]), 0.9, 5)
    pr = make_problem(m, uniform_policy(m))
    radius = np.array([[0.1, 0.8], [0.0, 0.0], [0.0, 0.0]])
    pi = robust_greedy_policy(pr, P, radius)
    assert pi[0, 0] == 1.0


def test_method_11_never_misses_and_returns_valid_policies():
    m = f3()
    pi_b = np.full((10, 2), 0.5)
    pr = make_problem(m, pi_b)
    jb = policy_value(m, pi_b)
    method = UniformRobustCertificate()
    deltas = np.array([0.01, 0.05, 0.2])
    for r in range(20):
        data = sample_trajectories(m, pi_b, 200, dataset_rng(7, r))
        pi, lb = method.fit(pr, data, deltas, dataset_rng(8, r))
        np.testing.assert_allclose(pi.sum(axis=1), 1.0)
        assert np.all(lb <= policy_value(m, pi) - jb + 1e-12)
        assert np.all(np.diff(lb) >= -1e-12)  # a larger delta gives a tighter bound


def test_calibrated_levels_pick_the_largest_qualifying_level():
    sim = np.array([0, 0, 0, 0.01, 0.01, 0.03, 0.06, 0.12, 0.25, 0.4])
    out = calibrated_levels(sim, np.array([0.05, 0.01, 0.2]))
    assert list(out) == [0.02, 0.01, 0.1]
    assert np.isnan(calibrated_levels(np.ones(len(LEVELS)), np.array([0.05]))[0])


def test_method_12_makes_no_claim_when_no_level_is_calibrated(monkeypatch):
    m = f3()
    pi_b = np.full((10, 2), 0.5)
    pr = make_problem(m, pi_b)
    data = sample_trajectories(m, pi_b, 100, dataset_rng(1, 0))
    cand, cert = data.split(0.5)
    method = SimulationCalibratedEnsemble(n_sim=5)
    monkeypatch.setattr(SimulationCalibratedEnsemble, "simulated_miss",
                        lambda self, *a: np.ones(len(LEVELS)))
    lb = method.lower_bounds(pr, cert, data, pi_b, np.array([0.05]), np.random.default_rng(0))
    assert lb[0] == -np.inf


def test_method_12_simulation_is_calibrated_when_the_model_is_the_truth():
    """When the data are so plentiful that the fitted model is the true MDP, the simulated miss
    rate at each level is close to the ensemble's miss rate in the true MDP (Proposition 4 says
    about 0.0756 at 0.05 for ten exact bootstrap members)."""
    m = random_mdp(3, n_states=4, n_actions=2)
    pi_b = uniform_policy(m)
    pr = make_problem(m, pi_b)
    data = sample_trajectories(m, pi_b, 400, dataset_rng(2, 0))
    sim = SimulationCalibratedEnsemble(n_sim=400).simulated_miss(pr, data,
                                                                 np.random.default_rng(1))
    assert 0.03 < sim[LEVELS.index(0.05)] < 0.14
    assert np.all(np.diff(sim) >= 0)
