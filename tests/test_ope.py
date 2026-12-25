"""Off-policy estimators against exact values.

The unbiasedness tests are exact: on a small MDP every trajectory the behaviour policy can produce
is enumerated with its probability, so each estimator's expectation is computed without sampling
error and compared with J(pi_e) to 1e-12.
"""

import itertools

import numpy as np
import pytest

from offcal.data import Trajectories, dataset_rng, sample_trajectories
from offcal.exact import finite_horizon_q, policy_value
from offcal.families import f1, f2, f3
from offcal.mdp import FiniteMDP, mixture_policy, uniform_policy
from offcal.ope import (
    cumulative_weights,
    dr_values,
    effective_sample_size,
    is_values,
    pdis_values,
    support_violation,
    wis,
    wpdis,
)


def all_trajectories(mdp, pi_b):
    """Every H-step trajectory with positive probability under pi_b, as one Trajectories object,
    and the probability of each. Rewards are realised rewards, as the sampler records them."""
    S, A, H = mdp.n_states, mdp.n_actions, mdp.horizon
    u = mdp.entry_reward if mdp.entry_reward is not None else np.zeros(S)
    eu = mdp.expect(u)
    rows, probs = [], []
    for s0 in np.flatnonzero(mdp.rho0):
        for steps in itertools.product(range(A), range(S), repeat=H):
            states, actions, rewards, props, p = [s0], [], [], [], mdp.rho0[s0]
            for a, s2 in zip(steps[::2], steps[1::2], strict=True):
                s = states[-1]
                p *= pi_b[s, a] * mdp.P[s, a, s2]
                if p == 0:
                    break
                states.append(s2)
                actions.append(a)
                rewards.append(mdp.R[s, a] - eu[s, a] + u[s2])
                props.append(pi_b[s, a])
            else:
                rows.append((states, actions, rewards, props))
                probs.append(p)
    st, ac, rw, pr = (np.array([r[i] for r in rows]) for i in range(4))
    return Trajectories(st, ac, rw.astype(float), pr.astype(float), mdp.gamma), np.array(probs)


def greedy_of(m, q):
    """Greedy policy of q over valid actions, ties split."""
    best = (q == np.where(m.valid, q, -np.inf).max(axis=1, keepdims=True)) & m.valid
    return best / best.sum(axis=1, keepdims=True)


def tiny_mdp(seed, entry=True, zero_action=False):
    rng = np.random.default_rng(seed)
    S, A, H = 3, 2, 3
    P = rng.dirichlet(np.ones(S), size=(S, A))
    R = rng.uniform(-1, 1, size=(S, A))
    u = rng.uniform(-1, 1, size=S) if entry else None
    if u is not None:  # R must be the expected realised reward
        R = R + P @ u
    m = FiniteMDP(P, R, rng.dirichlet(np.ones(S)), 0.9, H, entry_reward=u)
    pi_b = rng.dirichlet(np.ones(A), size=S)
    if zero_action:
        pi_b[0] = [1.0, 0.0]
    pi_e = rng.dirichlet(np.ones(A), size=S)
    return m, pi_b, pi_e


@pytest.mark.parametrize("seed", range(5))
def test_enumeration_is_a_distribution_with_the_right_mean(seed):
    m, pi_b, _ = tiny_mdp(seed)
    d, p = all_trajectories(m, pi_b)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert p @ d.returns() == pytest.approx(policy_value(m, pi_b), abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_unweighted_estimators_are_exactly_unbiased(seed):
    m, pi_b, pi_e = tiny_mdp(seed)
    d, p = all_trajectories(m, pi_b)
    j = policy_value(m, pi_e)
    rng = np.random.default_rng(100 + seed)
    q_arbitrary = rng.normal(size=(m.horizon + 1, m.n_states, m.n_actions))
    for values in (is_values(d, pi_e), pdis_values(d, pi_e), dr_values(d, pi_e, q_arbitrary),
                   dr_values(d, pi_e, finite_horizon_q(m, pi_e))):
        assert p @ values == pytest.approx(j, abs=1e-12)


def test_weights_have_mean_one():
    m, pi_b, pi_e = tiny_mdp(9)
    d, p = all_trajectories(m, pi_b)
    np.testing.assert_allclose(p @ cumulative_weights(d, pi_e), np.ones(m.horizon), atol=1e-12)


def test_without_support_importance_sampling_is_biased():
    m, pi_b, pi_e = tiny_mdp(3, zero_action=True)  # pi_b never takes action 1 in state 0
    pi_e[0] = [0.2, 0.8]
    assert support_violation(pi_e, pi_b) == pytest.approx(0.8)
    assert support_violation(pi_e, mixture_policy(m, pi_b, 0.5)) == 0.0
    d, p = all_trajectories(m, pi_b)
    assert abs(p @ is_values(d, pi_e) - policy_value(m, pi_e)) > 1e-3


def test_doubly_robust_with_true_q_has_zero_variance_when_dynamics_are_deterministic():
    rng = np.random.default_rng(4)
    S, A, H = 4, 3, 4
    nxt = rng.integers(S, size=(S, A))
    P = np.zeros((S, A, S))
    P[np.arange(S)[:, None], np.arange(A)[None, :], nxt] = 1.0
    m = FiniteMDP(P, rng.uniform(size=(S, A)), np.eye(S)[0], 0.9, H)
    pi_b = rng.dirichlet(np.ones(A), size=S)
    pi_e = rng.dirichlet(np.ones(A), size=S)
    d, p = all_trajectories(m, pi_b)
    v = dr_values(d, pi_e, finite_horizon_q(m, pi_e))
    np.testing.assert_allclose(v, policy_value(m, pi_e), atol=1e-12)
    assert np.std(pdis_values(d, pi_e)) > 0.01  # importance sampling alone does not


def test_on_policy_estimators_reduce_to_the_mean_return():
    m = f3()
    pi = mixture_policy(m, np.eye(m.n_actions)[np.zeros(m.n_states, int)], 0.3)
    d = sample_trajectories(m, pi, 500, dataset_rng(5))
    g = d.returns()
    for v in (is_values(d, pi), pdis_values(d, pi)):
        np.testing.assert_allclose(v, g, atol=1e-12)
    assert wis(d, pi) == pytest.approx(g.mean(), abs=1e-12)
    assert wpdis(d, pi) == pytest.approx(g.mean(), abs=1e-12)


def test_weighted_estimators_stay_in_range_and_are_consistent():
    """On a 5-step version of F1 the weights stay manageable and the self-normalised estimators
    land close to J(pi_e)."""
    base = f1(0)
    m = FiniteMDP(base.P, base.R, base.rho0, base.gamma, 5)
    pi_b = uniform_policy(m)
    pi_e = mixture_policy(m, greedy_of(m, finite_horizon_q(m, pi_b)[-1]), 0.3)
    j = policy_value(m, pi_e)
    d = sample_trajectories(m, pi_b, 40_000, dataset_rng(6))
    g = d.returns()
    assert g.min() <= wis(d, pi_e) <= g.max()
    span = g.max() - g.min()
    assert abs(wis(d, pi_e) - j) < 0.02 * span
    assert abs(wpdis(d, pi_e) - j) < 0.02 * span
    # pi_b is uniform and pi_e puts 0.775 on one action and 0.075 on each other everywhere, so
    # E_b[w^2] = (4 (0.775^2 + 3 * 0.075^2))^5 exactly and the ESS should be near n / E_b[w^2]
    second_moment = (4 * (0.775**2 + 3 * 0.075**2)) ** 5
    assert effective_sample_size(d, pi_e) == pytest.approx(d.n / second_moment, rel=0.25)
    # a target that never matches the logged actions has all weights zero: WIS is undefined
    never = np.zeros_like(pi_e)
    never[np.arange(m.n_states), (d.actions[0, 0] + 1) % m.n_actions] = 1.0
    single = d.subset(np.array([0]))
    assert np.isnan(wis(single, never)) and effective_sample_size(single, never) == 0.0


def test_long_horizons_collapse_the_effective_sample_size():
    """The same pair of policies over F1's 50 steps: 40,000 trajectories carry the information of
    a handful, which is why trajectory-weighted estimates are unreliable at this horizon."""
    m = f1(0)
    pi_b = uniform_policy(m)
    pi_e = mixture_policy(m, greedy_of(m, finite_horizon_q(m, pi_b)[-1]), 0.3)
    d = sample_trajectories(m, pi_b, 40_000, dataset_rng(6))
    assert effective_sample_size(d, pi_e) < 0.001 * d.n


@pytest.mark.parametrize("make", [lambda: f1(1), f2, f3])
def test_sampled_estimates_agree_with_exact_values(make):
    """Behaviour and target are close mixtures, so ratios stay near 1 and the sample standard
    error is reliable. Unbiasedness itself is tested exactly above."""
    m = make()
    greedy = greedy_of(m, finite_horizon_q(m, uniform_policy(m))[-1])
    pi_b = mixture_policy(m, greedy, 0.5)
    pi_e = mixture_policy(m, greedy, 0.45)
    j = policy_value(m, pi_e)
    d = sample_trajectories(m, pi_b, 20_000, dataset_rng(7))
    q_rough = finite_horizon_q(m, pi_b)  # a wrong but fixed model
    for v in (pdis_values(d, pi_e), dr_values(d, pi_e, q_rough),
              dr_values(d, pi_e, finite_horizon_q(m, pi_e))):
        assert abs(v.mean() - j) < 5 * v.std(ddof=1) / np.sqrt(d.n)


def test_dr_rejects_a_model_of_the_wrong_shape():
    m, pi_b, pi_e = tiny_mdp(0)
    d, _ = all_trajectories(m, pi_b)
    with pytest.raises(ValueError, match="q_hat"):
        dr_values(d, pi_e, np.zeros((m.horizon, m.n_states, m.n_actions)))
