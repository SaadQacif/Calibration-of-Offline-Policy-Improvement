"""Checks of the closed forms in offcal.theory (docs/derivations.md, sections 3 and 4)."""

import numpy as np
import pytest
from scipy import stats

from offcal.theory import calibrated_ensemble_miss_rate, correlated_kappa, ensemble_miss_rate


@pytest.mark.parametrize("kappa, lam, K", [(0.95, 0.0, 10), (0.5, 0.3, 10), (1.2, -0.2, 5)])
def test_noncentral_t_formula_matches_the_gaussian_model_by_simulation(kappa, lam, K):
    rng = np.random.default_rng(0)
    reps, delta = 400_000, 0.05
    a = rng.normal(lam, 1.0, reps)  # sigma_A = 1
    s = kappa * np.sqrt(rng.chisquare(K - 1, reps) / (K - 1))
    sim = np.mean(a > stats.norm.ppf(1 - delta) * s)
    exact = ensemble_miss_rate(kappa, lam, K, delta)
    assert abs(sim - exact) < 4 * np.sqrt(exact * (1 - exact) / reps)


def test_bootstrap_ensemble_of_independent_replicates_by_simulation():
    """Members are Delta_hat + sigma Z_k with Delta_hat = Delta + sigma W: the rate is the
    t formula of Corollary 4, 0.0757 for K = 10 at delta = 0.05."""
    rng = np.random.default_rng(1)
    reps, K, delta = 400_000, 10, 0.05
    w = rng.normal(size=reps)
    members = w[:, None] + rng.normal(size=(reps, K))
    lb = members.mean(1) - stats.norm.ppf(1 - delta) * members.std(1, ddof=1)
    sim = np.mean(lb > 0)
    exact = calibrated_ensemble_miss_rate(K, delta)
    assert exact == pytest.approx(0.0757, abs=5e-4)
    assert abs(sim - exact) < 4 * np.sqrt(exact * (1 - exact) / reps)


def test_correlated_members_by_simulation():
    rng = np.random.default_rng(2)
    reps, K, delta, rho, r = 400_000, 10, 0.05, 1.0, 0.6
    w, c = rng.normal(size=reps), rng.normal(size=reps)
    e = rho * (np.sqrt(r) * c[:, None] + np.sqrt(1 - r) * rng.normal(size=(reps, K)))
    members = w[:, None] + e
    lb = members.mean(1) - stats.norm.ppf(1 - delta) * members.std(1, ddof=1)
    sim = np.mean(lb > 0)
    exact = ensemble_miss_rate(correlated_kappa(rho, r, K), 0.0, K, delta)
    assert abs(sim - exact) < 4 * np.sqrt(exact * (1 - exact) / reps)


def test_monotonicity_and_limits():
    K, d = 10, 0.05
    assert ensemble_miss_rate(0.5, 0.0, K, d) > ensemble_miss_rate(1.0, 0.0, K, d)
    assert ensemble_miss_rate(1.0, 0.5, K, d) > ensemble_miss_rate(1.0, 0.0, K, d)
    assert calibrated_ensemble_miss_rate(10_000, d) == pytest.approx(d, abs=1e-3)
    assert all(calibrated_ensemble_miss_rate(k, d) > d for k in (2, 5, 10, 100))
    assert ensemble_miss_rate(0.0, 0.0, K, d) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        correlated_kappa(1.0, 1.0, K)


def test_formula_predicts_the_ensemble_method_on_a_small_problem():
    """The independent-target ensemble (method 7) on the two-step problem with Delta = 0. Its
    measured kappa and lambda give a predicted miss rate (Proposition 4) that the method's own
    rate matches within Monte Carlo error; kappa is close to the calibrated (1 + 1/K)^{-1/2}."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_certifiers import two_step

    from offcal.benchmark import make_problem
    from offcal.certifiers import EnsembleLCB
    from offcal.data import dataset_rng, sample_trajectories
    from offcal.exact import policy_value

    m = two_step(0.5, 0.5)
    pi_b = np.full((3, 2), 0.5)
    pi_c = np.tile([0.0, 1.0], (3, 1))
    pr = make_problem(m, pi_b)
    delta_true = policy_value(m, pi_c) - policy_value(m, pi_b)
    reps, K, z = 3000, 10, stats.norm.ppf(0.95)
    a, s2, miss = np.empty(reps), np.empty(reps), 0
    method = EnsembleLCB(False, K)
    for r in range(reps):
        d = sample_trajectories(m, pi_b, 80, dataset_rng(5, r))
        lb = method.lower_bounds(pr, d.split()[1], d, pi_c, np.array([0.05, 0.5]),
                                 dataset_rng(6, r))
        sd = (lb[1] - lb[0]) / z  # z_{0.5} = 0, so lb[1] is the mean
        a[r], s2[r] = lb[1] - delta_true, sd**2
        miss += lb[0] > delta_true
    kappa, lam = np.sqrt(s2.mean()) / a.std(), a.mean() / a.std()
    pred = ensemble_miss_rate(kappa, lam, K, 0.05)
    assert abs(kappa - (1 + 1 / K) ** -0.5) < 0.03
    assert abs(miss / reps - pred) < 4 * np.sqrt(pred * (1 - pred) / reps)
    assert miss / reps > 0.05  # above the nominal level, as Corollary 4 predicts


def test_misspecified_prior_bound_holds_by_simulation():
    """Proposition 5 on the setting of section 1.5 with the true transitions drawn with
    concentration 10 while the method assumes 1: the miss rate exceeds k / (M + 1) but stays
    below k / (M + 1) plus the mean one-sided Kolmogorov distance between the laws of Delta under
    the true and the assumed posterior (estimated from 1,000 draws of each, which biases the
    distance upwards and so loosens, never tightens, the check)."""
    from offcal.data import dataset_rng, sample_trajectories, transition_counts
    from offcal.exact import greedy_policy, optimal_q_infinite, policy_value
    from offcal.mdp import FiniteMDP
    from offcal.posterior import (
        batched_policy_values,
        order_statistic_lower_bound,
        sample_posterior_kernels,
    )

    S, A, M, delta, alpha_true, big, reps = 3, 2, 39, 0.1, 10.0, 1000, 800
    R = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    rho0, pi_b = np.array([1.0, 0.0, 0.0]), np.full((S, A), 0.5)
    miss, ks = 0, []
    for r in range(reps):
        rng = dataset_rng(2028, 10, r)
        m = FiniteMDP(rng.dirichlet(np.full(S, alpha_true), size=(S, A)), R, rho0, 0.9, 3)
        N = transition_counts(sample_trajectories(m, pi_b, 4, rng), S, A)
        mh = FiniteMDP((1 + N) / (1 + N).sum(-1, keepdims=True), R, rho0, 0.9, 3)
        pc = greedy_policy(mh, optimal_q_infinite(mh))

        def deltas(kernels, m=m, pc=pc):
            return batched_policy_values(kernels, m, pc) - batched_policy_values(kernels, m, pi_b)

        lb = order_statistic_lower_bound(deltas(sample_posterior_kernels(N, 1.0, M, rng)), delta)
        miss += policy_value(m, pc) - policy_value(m, pi_b) < lb
        zt = np.sort(deltas(sample_posterior_kernels(N, alpha_true, big, rng)))
        za = np.sort(deltas(sample_posterior_kernels(N, 1.0, big, rng)))
        grid = np.concatenate([zt, za])
        diff = (np.searchsorted(zt, grid, side="left") - np.searchsorted(za, grid, side="left"))
        ks.append(max(0.0, diff.max() / big))
    rate, bound = miss / reps, 4 / 40 + np.mean(ks)
    se = np.sqrt(rate * (1 - rate) / reps)
    assert rate > 0.1 + 2 * se  # misspecification breaks the level here
    assert rate < bound
