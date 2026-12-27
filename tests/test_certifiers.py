"""Track A methods. Validity is checked where the answer is known exactly: on a two-armed
problem with Delta = 0 the valid bounds certify at most a fraction delta of the time, and the
model-based machinery reproduces exact policy values."""

import numpy as np
import pytest
from scipy import stats

from offcal.benchmark import make_problem
from offcal.certifiers import (
    DirichletPosterior,
    EnsembleLCB,
    HCOPEBernstein,
    HCOPEStudentT,
    ModelBootstrap,
    WISBootstrap,
    batched_values,
    kernels_from_counts,
    maurer_pontil_lower,
    order_statistic_bounds,
    track_a_methods,
    trajectory_counts,
)
from offcal.data import dataset_rng, sample_trajectories, transition_counts
from offcal.exact import policy_value
from offcal.families import f1, f3
from offcal.mdp import FiniteMDP, uniform_policy
from offcal.posterior import order_statistic_lower_bound

DELTAS = np.array([0.01, 0.05, 0.1, 0.2])


def two_arm(p0, p1, horizon=1):
    """State 0: either action reaches state 1 (reward 1, realised) w.p. p_a, else state 2
    (reward 0); states 1 and 2 return to state 0 under either action, paying nothing."""
    P = np.zeros((3, 2, 3))
    P[0, 0] = [0, p0, 1 - p0]
    P[0, 1] = [0, p1, 1 - p1]
    P[1:, :, 0] = 1.0
    u = np.array([0.0, 1.0, 0.0])
    R = P @ u
    return FiniteMDP(P, R, np.array([1.0, 0, 0]), 0.9, horizon, entry_reward=u)


def two_step(p0, p1):
    """As :func:`two_arm` over two steps, but the pay-off comes one step later as the known
    reward R(1, .) = 1, so the value depends on the unknown kernel: J(a) = gamma * p_a. With
    rewards known, a one-step problem would hand model-based methods the answer."""
    P = np.zeros((3, 2, 3))
    P[0, 0] = [0, p0, 1 - p0]
    P[0, 1] = [0, p1, 1 - p1]
    P[1:, :, 0] = 1.0
    R = np.zeros((3, 2))
    R[1] = 1.0
    return FiniteMDP(P, R, np.array([1.0, 0, 0]), 0.9, 2)


Z975 = stats.norm.ppf(0.975)


def wilson_lower(k, n, z=Z975):
    p = k / n
    c = z * z / n
    return ((p + c / 2) - z * np.sqrt(p * (1 - p) / n + c / (4 * n))) / (1 + c)


def test_order_statistic_bounds_match_the_posterior_rule():
    x = np.random.default_rng(0).normal(size=1999)
    for d in DELTAS:
        assert order_statistic_bounds(x, np.array([d]))[0] == order_statistic_lower_bound(x, d)
    assert order_statistic_bounds(x[:10], np.array([0.05]))[0] == -np.inf


def test_maurer_pontil_is_valid_on_bernoulli_data():
    rng = np.random.default_rng(1)
    z = rng.random((4000, 30)) < 0.4
    misses = sum(maurer_pontil_lower(row.astype(float), 0.05) > 0.4 for row in z)
    assert misses / 4000 <= 0.05


@pytest.mark.parametrize("method, valid", [(HCOPEStudentT(), "approx"),
                                           (HCOPEBernstein(), "exact"),
                                           (WISBootstrap(n_boot=400), "approx"),
                                           (ModelBootstrap(n_boot=400), "approx")])
def test_no_improvement_is_certified_at_most_delta_of_the_time(method, valid):
    """Delta = 0 exactly: the candidate plays arm 1, behaviour mixes both arms, both lead to the
    paying state with probability 0.5. Every certification is false."""
    m = two_step(0.5, 0.5)
    pi_b = np.full((3, 2), 0.5)
    pi_c = np.tile([0.0, 1.0], (3, 1))
    pr = make_problem(m, pi_b)
    reps, false = 1500, 0
    for r in range(reps):
        d = sample_trajectories(m, pi_b, 80, dataset_rng(5, r))
        cert = d.split()[1]
        false += method.lower_bounds(pr, cert, d, pi_c, np.array([0.05]), dataset_rng(6, r))[0] > 0
    if valid == "exact":
        assert false / reps <= 0.05
    else:  # asymptotic methods: not significantly above delta
        assert wilson_lower(false, reps) < 0.05


def test_methods_certify_a_clear_improvement():
    m = two_arm(0.2, 0.8)
    pi_b = np.full((3, 2), 0.5)
    pi_c = np.tile([0.0, 1.0], (3, 1))
    pr = make_problem(m, pi_b)
    d = sample_trajectories(m, pi_b, 400, dataset_rng(7))
    big = sample_trajectories(m, pi_b, 4000, dataset_rng(7))
    for method in track_a_methods():
        # the robust bound is exact but conservative: it needs ten times the data here
        data = big if method.name == "robust_model" else d
        lb = method.lower_bounds(pr, data.split()[1], data, pi_c, DELTAS, dataset_rng(8))
        assert lb.shape == (4,)
        assert lb[1] > 0, method.name
        assert np.all(np.diff(lb) >= -1e-12), method.name  # larger delta, higher bound


def test_batched_values_equal_exact_values():
    m = f1(0)
    rng = np.random.default_rng(9)
    kernels = rng.dirichlet(np.ones(m.n_states), size=(3, m.n_states, m.n_actions))
    pr = make_problem(m, uniform_policy(m))
    pi = rng.dirichlet(np.ones(m.n_actions), size=m.n_states)
    vals = batched_values(kernels, pr, [pi, pr.pi_b])
    for b in range(3):
        mb = FiniteMDP(kernels[b], m.R, m.rho0, m.gamma, m.horizon)
        assert vals[0, b] == pytest.approx(policy_value(mb, pi), abs=1e-12)
        assert vals[1, b] == pytest.approx(policy_value(mb, pr.pi_b), abs=1e-12)
    same = np.repeat(kernels[:1], 4, axis=0)  # with identical members, shared = independent
    np.testing.assert_allclose(batched_values(same, pr, [pi], True),
                               batched_values(same, pr, [pi], False), atol=1e-12)


def test_trajectory_counts_add_up_to_transition_counts():
    m = f3()
    d = sample_trajectories(m, uniform_policy(m), 30, dataset_rng(10))
    per = trajectory_counts(d, m.n_states, m.n_actions)
    np.testing.assert_array_equal(per.sum(axis=0).reshape(m.P.shape),
                                  transition_counts(d, m.n_states, m.n_actions))
    K = kernels_from_counts(per.sum(axis=0)[None], m.n_states, m.n_actions)
    np.testing.assert_allclose(K.sum(axis=-1), 1.0)


def test_posterior_certifier_uses_the_whole_dataset_and_is_reproducible():
    m = f3()
    pr = make_problem(m, uniform_policy(m))
    d = sample_trajectories(m, uniform_policy(m), 100, dataset_rng(11))
    pi_c = np.tile([1.0, 0.0], (m.n_states, 1))
    meth = DirichletPosterior(n_samples=199)
    a = meth.lower_bounds(pr, d.split()[1], d, pi_c, DELTAS, dataset_rng(12))
    b = meth.lower_bounds(pr, d.split()[0], d, pi_c, DELTAS, dataset_rng(12))
    np.testing.assert_array_equal(a, b)  # the certification split plays no role


def test_shared_targets_shrink_the_ensemble_spread():
    """Members that back up a common target disagree only through one step of their own
    kernel, so their spread is smaller than that of independent members."""
    m = f3()
    pr = make_problem(m, uniform_policy(m))
    d = sample_trajectories(m, uniform_policy(m), 200, dataset_rng(13))
    cert = d.split()[1]
    pi_c = np.tile([1.0, 0.0], (m.n_states, 1))
    lo_shared = EnsembleLCB(True, 50).lower_bounds(pr, cert, d, pi_c, DELTAS, dataset_rng(14))
    lo_indep = EnsembleLCB(False, 50).lower_bounds(pr, cert, d, pi_c, DELTAS, dataset_rng(14))
    spread = lambda lo: lo[-1] - lo[0]  # noqa: E731 (proportional to the ensemble sd)
    assert spread(lo_shared) < spread(lo_indep)


def test_independent_ensemble_is_the_normal_approximation_of_the_model_bootstrap():
    """With the same random stream, the independent-target ensemble's members are exactly the
    model bootstrap's resampled models, so its bound is mean - z sd of the same values."""
    from offcal.certifiers import _resampled_kernels

    m = f3()
    pr = make_problem(m, uniform_policy(m))
    d = sample_trajectories(m, uniform_policy(m), 300, dataset_rng(20))
    cert = d.split()[1]
    pi_c = np.tile([1.0, 0.0], (m.n_states, 1))
    lb = EnsembleLCB(False, 500).lower_bounds(pr, cert, d, pi_c, DELTAS, dataset_rng(21))
    jc, jb = batched_values(_resampled_kernels(cert, pr, 500, dataset_rng(21)), pr,
                            [pi_c, pr.pi_b])
    z = jc - jb
    np.testing.assert_allclose(lb, z.mean() - stats.norm.ppf(1 - DELTAS) * z.std(ddof=1),
                               rtol=1e-12)


def test_proposition_2_at_study_settings_through_the_certifier():
    """Proposition 2 rerun at the study's M = 1,999 and delta = 0.05, end to end through the
    certifier interface (candidate from the first half, posterior from all the data). Test MDPs
    are drawn from the method's own Dirichlet(1) prior (a small development problem, not G4).
    Lemma 1 makes the prior-averaged miss rate exactly k / (M + 1) = 0.05."""
    from offcal.benchmark import candidate_policy

    S, A, H, n, reps = 4, 2, 8, 12, 3000
    R = np.zeros((S, A))
    R[S - 1] = 1.0
    rho0 = np.eye(S)[0]
    pi_b = np.full((S, A), 0.5)
    meth = DirichletPosterior()  # M = 1,999, alpha0 = 1
    misses = 0
    for r in range(reps):
        rng = dataset_rng(2027, r)
        mdp = FiniteMDP(rng.dirichlet(np.ones(S), size=(S, A)), R, rho0, 0.9, H)
        pr = make_problem(mdp, pi_b)
        d = sample_trajectories(mdp, pi_b, n, rng)
        cand, cert = d.split()
        pi_c = candidate_policy(pr, cand)
        lb = meth.lower_bounds(pr, cert, d, pi_c, np.array([0.05]), rng)[0]
        misses += lb > policy_value(mdp, pi_c) - policy_value(mdp, pi_b)
    se = np.sqrt(0.05 * 0.95 / reps)
    assert abs(misses / reps - 0.05) < 4 * se


def test_wis_bootstrap_gives_no_claim_when_most_resamples_carry_no_weight():
    """Over 50 steps of uniform behaviour almost no trajectory follows a deterministic candidate,
    so most resamples have all weights zero; such a resample has no WIS estimate and must count
    as -inf, not as an estimate of zero."""
    m = f3()
    pi_b = uniform_policy(m)
    pr = make_problem(m, pi_b)
    d = sample_trajectories(m, pi_b, 40, dataset_rng(31))
    cert = d.split()[1]
    pi_c = np.tile([1.0, 0.0], (m.n_states, 1))
    lb = WISBootstrap().lower_bounds(pr, cert, d, pi_c, DELTAS, dataset_rng(32))
    assert np.all(lb == -np.inf)


def test_resampled_models_give_unseen_pairs_a_self_loop():
    """The rule of Hanna, Stone and Niekum (2017), shared with offcal.benchmark.empirical_mdp."""
    from offcal.certifiers import kernels_from_counts

    S, A = 3, 2
    counts = np.zeros((1, S, A, S))
    counts[0, 0, 0, 2] = 4
    P = kernels_from_counts(counts, S, A)[0]
    np.testing.assert_allclose(P[0, 0], [0, 0, 1])
    for s, a in [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]:
        np.testing.assert_allclose(P[s, a], np.eye(S)[s])


def test_sparse_resampling_equals_the_dense_product():
    from offcal.certifiers import _resampled_kernels, kernels_from_counts, trajectory_counts

    m = f3()
    pi_b = uniform_policy(m)
    pr = make_problem(m, pi_b)
    cert = sample_trajectories(m, pi_b, 60, dataset_rng(40)).split()[1]
    fast = _resampled_kernels(cert, pr, 50, dataset_rng(41))
    weights = dataset_rng(41).multinomial(cert.n, np.full(cert.n, 1.0 / cert.n), size=50)
    dense = kernels_from_counts(weights.astype(float) @ trajectory_counts(cert, m.n_states,
                                                                           m.n_actions),
                                m.n_states, m.n_actions)
    np.testing.assert_array_equal(fast, dense)
