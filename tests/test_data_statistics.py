"""Formal goodness-of-fit tests of the trajectory sampler.

Each check is a classical hypothesis test at level ALPHA = 1e-4 with a fixed seed, so a correct
sampler fails a given check with probability 1e-4 per seed and the suite is deterministic. The
last test shows the checks have power: they reject a sampler whose transitions are off by 0.03
probability mass.
"""

import numpy as np
import pytest
from scipy import stats

from offcal.data import dataset_rng, empirical_occupancy, sample_trajectories, transition_counts
from offcal.exact import occupancy, policy_value

from .conftest import random_mdp, random_policy

ALPHA = 1e-4


def gof_pvalue(observed: np.ndarray, probs: np.ndarray) -> float:
    """Pearson chi-square goodness of fit, pooling cells with expected count < 5 into one."""
    observed = np.asarray(observed, dtype=float)
    expected = observed.sum() * np.asarray(probs, dtype=float)
    if np.any(observed[expected == 0] > 0):
        return 0.0  # an impossible outcome was observed
    keep = expected >= 5
    obs = list(observed[keep])
    exp = list(expected[keep])
    if (~keep).any() and expected[~keep].sum() > 0:
        obs.append(observed[~keep].sum())
        exp.append(expected[~keep].sum())
    if len(obs) < 2:
        return 1.0
    return float(stats.chisquare(obs, exp).pvalue)


@pytest.fixture(scope="module")
def big_dataset():
    m = random_mdp(11, n_states=6, n_actions=3, horizon=8, invalid_frac=0.3)
    pi = random_policy(m, 11)
    return m, pi, sample_trajectories(m, pi, 60_000, dataset_rng(11))


def test_initial_states_follow_rho0(big_dataset):
    m, _, d = big_dataset
    counts = np.bincount(d.states[:, 0], minlength=m.n_states)
    assert gof_pvalue(counts, m.rho0) > ALPHA


def test_actions_follow_the_behaviour_policy_in_every_state(big_dataset):
    m, pi, d = big_dataset
    s, a = d.states[:, :-1].ravel(), d.actions.ravel()
    pvals = [gof_pvalue(np.bincount(a[s == x], minlength=m.n_actions), pi[x])
             for x in range(m.n_states) if (s == x).sum() >= 100]
    assert len(pvals) >= 3
    assert min(pvals) > ALPHA / len(pvals)  # Bonferroni over states


def test_transitions_follow_P_for_every_well_visited_pair(big_dataset):
    m, _, d = big_dataset
    N = transition_counts(d, m.n_states, m.n_actions)
    pairs = [(s, a) for s in range(m.n_states) for a in range(m.n_actions) if N[s, a].sum() >= 200]
    assert len(pairs) >= 5
    pvals = [gof_pvalue(N[s, a], m.P[s, a]) for s, a in pairs]
    assert min(pvals) > ALPHA / len(pvals)


def test_markov_property_next_state_ignores_the_previous_action(big_dataset):
    # for a fixed (s_t, a_t), the next state must be independent of a_{t-1}
    m, _, d = big_dataset
    s_t, a_t = d.states[:, 1:-1].ravel(), d.actions[:, 1:].ravel()
    a_prev, s_next = d.actions[:, :-1].ravel(), d.states[:, 2:].ravel()
    tested = 0
    for s in range(m.n_states):
        for a in range(m.n_actions):
            mask = (s_t == s) & (a_t == a)
            if mask.sum() < 2000:
                continue
            table = np.zeros((m.n_actions, m.n_states))
            np.add.at(table, (a_prev[mask], s_next[mask]), 1)
            table = table[table.sum(1) > 0][:, table.sum(0) > 0]
            if min(table.shape) < 2:
                continue
            assert stats.chi2_contingency(table).pvalue > ALPHA
            tested += 1
    assert tested >= 1


def test_mean_return_unbiased_two_sided(big_dataset):
    m, pi, d = big_dataset
    g = d.returns()
    z = (g.mean() - policy_value(m, pi)) / (g.std(ddof=1) / np.sqrt(d.n))
    assert 2 * stats.norm.sf(abs(z)) > ALPHA


def test_empirical_occupancy_cellwise_z_tests(big_dataset):
    # each trajectory carries the same total weight, so the empirical occupancy is the mean of
    # per-trajectory occupancies; test every visited cell with Bonferroni correction
    m, pi, d = big_dataset
    w = m.gamma ** np.arange(m.horizon) / m.discount_mass
    per_traj = np.zeros((d.n, m.n_states * m.n_actions))
    idx = d.states[:, :-1] * m.n_actions + d.actions
    np.add.at(per_traj, (np.repeat(np.arange(d.n), m.horizon), idx.ravel()),
              np.tile(w, d.n))
    np.testing.assert_allclose(per_traj.mean(0).reshape(m.n_states, m.n_actions),
                               empirical_occupancy(d, m.n_states, m.n_actions), atol=1e-12)
    exact = occupancy(m, pi).ravel()
    se = per_traj.std(0, ddof=1) / np.sqrt(d.n)
    cells = se > 0
    z = (per_traj.mean(0)[cells] - exact[cells]) / se[cells]
    assert 2 * stats.norm.sf(np.abs(z)).min() > ALPHA / cells.sum()
    assert np.all(exact[~cells] == per_traj.mean(0)[~cells])


def test_streams_with_different_keys_are_uncorrelated():
    x = dataset_rng(0, 1, 2, 3).random(200_000)
    y = dataset_rng(0, 1, 2, 4).random(200_000)
    assert stats.pearsonr(x, y).pvalue > ALPHA
    assert stats.kstest(x, "uniform").pvalue > ALPHA


def test_the_checks_have_power_against_a_slightly_wrong_kernel(big_dataset):
    # data from the true MDP, tested against a kernel with 0.03 mass moved: must be rejected
    m, _, d = big_dataset
    N = transition_counts(d, m.n_states, m.n_actions)
    s, a = np.unravel_index(np.argmax(N.sum(axis=2)), N.shape[:2])
    wrong = m.P[s, a].copy()
    i, j = np.argmax(wrong), np.argmin(wrong)
    wrong[i] -= 0.03
    wrong[j] += 0.03
    assert gof_pvalue(N[s, a], wrong) < ALPHA
    assert gof_pvalue(N[s, a], m.P[s, a]) > ALPHA


def test_gof_helper_flags_impossible_outcomes():
    assert gof_pvalue(np.array([10, 1]), np.array([1.0, 0.0])) == 0.0
