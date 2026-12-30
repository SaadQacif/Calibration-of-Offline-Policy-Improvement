"""The benchmark interface and the shared candidate rule. Development families only."""

import numpy as np
import pytest

from offcal.benchmark import candidate_policy, empirical_mdp, make_problem, realised_reward_range
from offcal.coverage import optimal_policy
from offcal.data import Trajectories, dataset_rng, sample_trajectories, transition_counts
from offcal.exact import policy_value
from offcal.families import f1, f2, f3
from offcal.mdp import discount_mass, uniform_policy
from offcal.sparse import SparseMDP


def test_problem_hides_the_kernel_and_bounds_returns():
    m = f3()
    pr = make_problem(m, uniform_policy(m))
    assert not hasattr(pr, "P") and not hasattr(pr, "T")
    mass = discount_mass(m.gamma, m.horizon)
    assert (pr.return_lo, pr.return_hi) == pytest.approx((0.0, mass))
    d = sample_trajectories(m, uniform_policy(m), 2000, dataset_rng(1))
    assert pr.return_lo <= d.returns().min() and d.returns().max() <= pr.return_hi


def test_realised_reward_range_covers_logged_rewards_and_works_on_sparse():
    m = f2()  # entry rewards: realised rewards differ from R
    lo, hi = realised_reward_range(m)
    d = sample_trajectories(m, uniform_policy(m), 5000, dataset_rng(2))
    assert lo <= d.rewards.min() and d.rewards.max() <= hi
    assert (lo, hi) == pytest.approx((-1.0, 1.0))
    assert realised_reward_range(SparseMDP.from_dense(m)) == pytest.approx((lo, hi))


def test_empirical_mdp_is_the_mle_with_self_loops_where_unseen():
    m = f3()
    pr = make_problem(m, uniform_policy(m))
    d = sample_trajectories(m, uniform_policy(m), 50, dataset_rng(3))
    counts = transition_counts(d, m.n_states, m.n_actions)
    e = empirical_mdp(pr, counts)
    seen = counts.sum(axis=2) > 0
    np.testing.assert_allclose(e.P[seen], counts[seen] / counts[seen].sum(axis=1, keepdims=True))
    for s, a in zip(*np.nonzero(~seen), strict=True):
        assert e.P[s, a, s] == 1.0


def test_candidate_is_optimal_with_plenty_of_data():
    for m in (f3(), f1(0)):
        d = sample_trajectories(m, uniform_policy(m), 4000, dataset_rng(4))
        pi_c = candidate_policy(make_problem(m, uniform_policy(m)), d)
        assert policy_value(m, pi_c) == pytest.approx(policy_value(m, optimal_policy(m)), rel=1e-6)


def test_candidate_never_picks_an_untried_action_when_a_tried_one_exists():
    m = f3()
    pr = make_problem(m, uniform_policy(m))
    # one trajectory that only ever goes "back" from the start: forward is untried there
    H = m.horizon
    d = Trajectories(np.zeros((1, H + 1), dtype=int), np.ones((1, H), dtype=int),
                     np.full((1, H), 0.05), np.full((1, H), 0.5), m.gamma)
    pi_c = candidate_policy(pr, d)
    assert pi_c[0, 1] == 1.0  # the tried action, despite its tiny reward
    np.testing.assert_allclose(pi_c[5], [0.5, 0.5])  # nothing tried: tie split uniformly


def test_candidate_keeps_to_tried_actions_when_their_value_equals_the_floor():
    """One state, two actions, zero reward everywhere, data on the first action only: the tried
    action's value equals the floor given to untried pairs, and the tie must not give the untried
    action any weight (for gamma < 1 and for gamma = 1)."""
    from offcal.mdp import FiniteMDP

    for gamma, H in ((0.9, 5), (1.0, 5)):
        m = FiniteMDP(np.ones((1, 2, 1)), np.zeros((1, 2)), np.ones(1), gamma, H)
        pr = make_problem(m, np.array([[1.0, 0.0]]))
        d = Trajectories(np.zeros((3, H + 1), dtype=int), np.zeros((3, H), dtype=int),
                         np.zeros((3, H)), np.ones((3, H)), gamma)
        np.testing.assert_array_equal(candidate_policy(pr, d), [[1.0, 0.0]])


def test_problem_reward_function_does_not_reveal_the_dynamics():
    """Two gridworlds that differ only in their slip probability have different expected
    rewards R (a slip can land on a trap) but give methods the same reward function."""
    from offcal.families import gridworld

    a, b = f2(), gridworld(6, (5, 5), ((1, 3), (3, 1), (4, 4)), slip=0.3)
    assert not np.allclose(a.R, b.R)
    pa, pb = make_problem(a, uniform_policy(a)), make_problem(b, uniform_policy(b))
    np.testing.assert_array_equal(pa.pair_reward, pb.pair_reward)
    np.testing.assert_array_equal(pa.entry_reward, pb.entry_reward)
    # and with the true kernel the expected reward is recovered exactly
    np.testing.assert_allclose(pa.expected_reward(a.P), a.R, atol=1e-12)


def test_model_values_with_entry_rewards_match_exact_values():
    from offcal.certifiers import batched_values

    m = f2()
    pr = make_problem(m, uniform_policy(m))
    pi = np.random.default_rng(0).dirichlet(np.ones(4), size=m.n_states)
    vals = batched_values(m.P[None], pr, [pi, pr.pi_b])
    assert vals[0, 0] == pytest.approx(policy_value(m, pi), abs=1e-12)
    assert vals[1, 0] == pytest.approx(policy_value(m, uniform_policy(m)), abs=1e-12)
    d = sample_trajectories(m, uniform_policy(m), 3000, dataset_rng(5))
    pi_c = candidate_policy(pr, d)
    assert policy_value(m, pi_c) == pytest.approx(policy_value(m, optimal_policy(m)), rel=1e-2)


def test_candidate_rule_with_gamma_one_uses_h_steps_to_go():
    """With gamma = 1 (as in G1) the candidate is greedy for the values with H steps to go in the
    maximum-likelihood model; with plenty of data that is the finite-horizon optimum."""
    from offcal.benchmark import candidate_policy
    from offcal.data import dataset_rng, sample_trajectories
    from offcal.exact import greedy_policy, optimal_q_finite, policy_value
    from offcal.families import f3
    from offcal.mdp import FiniteMDP, uniform_policy

    m0 = f3()
    m = FiniteMDP(m0.P, m0.R, m0.rho0, 1.0, 9)
    pi_b = uniform_policy(m)
    pr = make_problem(m, pi_b)
    pi_c = candidate_policy(pr, sample_trajectories(m, pi_b, 20000, dataset_rng(3)))
    best = policy_value(m, greedy_policy(m, optimal_q_finite(m)))
    assert np.isclose(policy_value(m, pi_c), best, atol=1e-6)
    few = candidate_policy(pr, sample_trajectories(m, pi_b, 2, dataset_rng(4)))
    assert np.allclose(few.sum(axis=1), 1.0)
