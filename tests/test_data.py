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
    # coarse sanity check; the formal cell-wise tests are in test_data_statistics.py
    assert np.abs(emp - exact).max() < 0.01


def test_transition_counts_are_consistent():
    m = random_mdp(3, horizon=5)
    d = sample_trajectories(m, random_policy(m, 3), 500, dataset_rng(3))
    N = transition_counts(d, m.n_states, m.n_actions)
    assert N.sum() == 500 * 5
    s, a, s2 = d.states[0, 2], d.actions[0, 2], d.states[0, 3]
    assert N[s, a, s2] >= 1
    # every counted transition must be possible (goodness of fit is in test_data_statistics.py)
    assert np.all(m.P[N > 0] > 0)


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


def test_sparse_and_dense_samplers_draw_identical_trajectories(seed):
    """Both samplers apply the same inverse-CDF rule to the same uniforms, so with the same seed
    they must return exactly the same data. This checks the sparse sampler's exactness."""
    from offcal.sparse import SparseMDP

    from .test_sparse import random_sparse_mdp

    sparse_mdp = random_sparse_mdp(seed, S=40, A=4, K=5, horizon=20)
    dense_mdp = sparse_mdp.to_dense()
    pi = random_policy(dense_mdp, seed)
    a = sample_trajectories(sparse_mdp, pi, 3000, dataset_rng(9, seed))
    b = sample_trajectories(dense_mdp, pi, 3000, dataset_rng(9, seed))
    np.testing.assert_array_equal(a.states, b.states)
    np.testing.assert_array_equal(a.actions, b.actions)
    np.testing.assert_array_equal(a.rewards, b.rewards)
    # and a dense random MDP converted to sparse (every row full)
    d = random_mdp(seed, invalid_frac=0.3)
    s = SparseMDP.from_dense(d)
    pi = random_policy(d, seed + 1)
    np.testing.assert_array_equal(sample_trajectories(s, pi, 2000, dataset_rng(8, seed)).states,
                                  sample_trajectories(d, pi, 2000, dataset_rng(8, seed)).states)


def test_sparse_sampler_is_exact_at_large_row_indices():
    """Keys r + cdf lose precision for large r; the correction step must still return the exact
    inverse-CDF index. Rows near the end of a 30,000-row matrix are compared with a direct
    per-row computation."""
    import scipy.sparse as sp

    from offcal.data import _SparseRowSampler

    rng = np.random.default_rng(0)
    n_rows, S, K = 30_000, 50, 4
    cols = np.stack([rng.choice(S, K, replace=False) for _ in range(n_rows)])
    probs = rng.dirichlet(np.ones(K), size=n_rows)
    T = sp.csr_matrix((probs.ravel(), (np.repeat(np.arange(n_rows), K), cols.ravel())),
                      shape=(n_rows, S))
    T.sort_indices()
    sampler = _SparseRowSampler(T)
    rows = np.arange(n_rows - 5000, n_rows).repeat(4)
    got = sampler(rows, np.random.default_rng(1))
    u = np.random.default_rng(1).random(rows.shape[0])
    for i, r in enumerate(rows):
        lo, hi = T.indptr[r], T.indptr[r + 1]
        c = np.cumsum(T.data[lo:hi])
        c /= c[-1]
        c[-1] = 1.0
        assert got[i] == T.indices[lo + int((u[i] >= c).sum())]


def test_entry_rewards_are_realised_and_unbiased():
    """With an entry reward the logged reward depends on the landing state, but its mean given
    (s, a) is still R(s, a). Checked on the F2 gridworld, where slips can land on a trap."""
    from offcal.families import f2
    from offcal.mdp import uniform_policy

    m = f2()
    d = sample_trajectories(m, uniform_policy(m), 60_000, dataset_rng(3))
    s, a, s2, r = (d.states[:, :-1].ravel(), d.actions.ravel(), d.states[:, 1:].ravel(),
                   d.rewards.ravel())
    # realised values are exactly the entry reward of the landing cell (no step cost in F2)
    np.testing.assert_allclose(r, m.entry_reward[s2] * (s2 != s), atol=1e-12)
    # unbiased: mean realised reward of a well-visited pair next to the goal is R(s, a)
    above_goal, down = 4 * 6 + 5, 1
    mask = (s == above_goal) & (a == down)
    assert mask.sum() > 200
    se = r[mask].std(ddof=1) / np.sqrt(mask.sum())
    assert abs(r[mask].mean() - m.R[above_goal, down]) < 5 * se
    # the mean return still matches the exact value
    g = d.returns()
    assert abs(g.mean() - policy_value(m, uniform_policy(m))) < 5 * g.std(ddof=1) / np.sqrt(d.n)


def test_entry_reward_validation():
    from offcal.mdp import FiniteMDP

    with pytest.raises(ValueError, match="entry_reward"):
        FiniteMDP(np.ones((2, 1, 2)) / 2, np.zeros((2, 1)), np.array([1.0, 0.0]), 0.9, 2,
                  entry_reward=np.zeros(3))
