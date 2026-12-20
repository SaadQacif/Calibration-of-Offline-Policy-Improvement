import numpy as np
import pytest

from offcal.data import (
    dataset_rng,
    empirical_occupancy,
    sample_trajectories,
    transition_counts,
)
from offcal.exact import occupancy, policy_value
from offcal.mdp import FiniteMDP

from .conftest import random_mdp, random_policy


def test_dataset_rng_is_reproducible_and_key_dependent():
    a = dataset_rng(1, 2, 3).random(5)
    np.testing.assert_array_equal(a, dataset_rng(1, 2, 3).random(5))
    assert not np.array_equal(a, dataset_rng(1, 2, 4).random(5))
    assert not np.array_equal(a, dataset_rng(2, 2, 3).random(5))
    with pytest.raises(ValueError):
        dataset_rng(1, -1)


def test_shapes_types_and_determinism(seed):
    m = random_mdp(seed, horizon=7, invalid_frac=0.3)
    pi = random_policy(m, seed)
    d1 = sample_trajectories(m, pi, 13, dataset_rng(0, seed))
    d2 = sample_trajectories(m, pi, 13, dataset_rng(0, seed))
    assert d1.states.shape == (13, 8) and d1.actions.shape == (13, 7)
    assert d1.rewards.shape == d1.propensities.shape == (13, 7)
    assert (d1.n, d1.horizon) == (13, 7)
    for name in ("states", "actions", "rewards", "propensities"):
        np.testing.assert_array_equal(getattr(d1, name), getattr(d2, name))


def test_never_samples_zero_probability_events():
    # three states; zero-probability entries at the start, middle and end of every row
    P = np.zeros((3, 3, 3))
    P[:, :, 1] = 1.0
    P[0, 1] = [0.0, 0.0, 1.0]
    P[2, 2] = [0.5, 0.0, 0.5]
    R = np.arange(9, dtype=float).reshape(3, 3)
    valid = np.array([[False, True, True], [True, False, True], [True, True, False]])
    m = FiniteMDP(P, R, np.array([0.0, 1.0, 0.0]), 0.9, 6, valid)
    pi = np.array([[0.0, 0.3, 0.7], [0.6, 0.0, 0.4], [0.2, 0.8, 0.0]])
    d = sample_trajectories(m, pi, 20_000, dataset_rng(5))
    assert np.all(d.states[:, 0] == 1)
    assert np.all(pi[d.states[:, :-1], d.actions] > 0)
    assert np.all(P[d.states[:, :-1], d.actions, d.states[:, 1:]] > 0)
    np.testing.assert_array_equal(d.propensities, pi[d.states[:, :-1], d.actions])


def test_mean_return_matches_exact_value(seed):
    m = random_mdp(seed, horizon=12, invalid_frac=0.3)
    pi = random_policy(m, seed + 1)
    g = sample_trajectories(m, pi, 50_000, dataset_rng(1, seed)).returns()
    se = g.std(ddof=1) / np.sqrt(len(g))
    assert abs(g.mean() - policy_value(m, pi)) < 5 * se


def test_empirical_occupancy_matches_exact_occupancy(seed):
    m = random_mdp(seed, horizon=10, invalid_frac=0.3)
    pi = random_policy(m, seed + 2)
    d = sample_trajectories(m, pi, 40_000, dataset_rng(2, seed))
    emp = empirical_occupancy(d, m.n_states, m.n_actions)
    exact = occupancy(m, pi)
    assert emp.sum() == pytest.approx(1.0)
    assert np.all(emp[exact == 0] == 0)
    # generous tolerance for 40k trajectories; a sampling bug shifts cells by far more
    assert np.abs(emp - exact).max() < 0.01


def test_transition_counts_are_consistent():
    m = random_mdp(3, horizon=5)
    d = sample_trajectories(m, random_policy(m, 3), 500, dataset_rng(3))
    N = transition_counts(d, m.n_states, m.n_actions)
    assert N.sum() == 500 * 5
    s, a, s2 = d.states[0, 2], d.actions[0, 2], d.states[0, 3]
    assert N[s, a, s2] >= 1
    # empirical transition frequencies approach P where data are plentiful
    many = N.sum(axis=2) > 300
    P_hat = N[many] / N[many].sum(axis=1, keepdims=True)
    assert np.abs(P_hat - m.P[many]).max() < 0.15


def test_reward_noise_is_mean_zero():
    m = random_mdp(4, horizon=8)
    pi = random_policy(m, 4)
    clean = sample_trajectories(m, pi, 30_000, dataset_rng(4))
    noisy = sample_trajectories(m, pi, 30_000, dataset_rng(4), reward_noise=0.5)
    np.testing.assert_array_equal(clean.actions, noisy.actions)  # same stream for the trajectory
    diff = noisy.rewards - clean.rewards
    assert abs(diff.mean()) < 5 * 0.5 / np.sqrt(diff.size)
    assert diff.std() == pytest.approx(0.5, rel=0.02)


def test_split_and_validation():
    m = random_mdp(0, horizon=3)
    d = sample_trajectories(m, random_policy(m, 0), 10, dataset_rng(0))
    a, b = d.split(0.5)
    assert (a.n, b.n) == (5, 5)
    np.testing.assert_array_equal(np.vstack([a.states, b.states]), d.states)
    with pytest.raises(ValueError):
        d.split(0.01)
    with pytest.raises(ValueError):
        sample_trajectories(m, random_policy(m, 0), 0, dataset_rng(0))
    with pytest.raises(ValueError):
        sample_trajectories(m, random_policy(m, 0), 5, dataset_rng(0), reward_noise=-1.0)
