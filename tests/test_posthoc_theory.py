"""Checks of the results added in docs/derivations.md, Sections 1.6, 3.4 and 8."""

import numpy as np
import pytest
from scipy.stats import binom, norm

from offcal import confirmatory as cf
from offcal.benchmark import make_problem
from offcal.certifiers import DirichletPosterior
from offcal.coverage import behaviour_policy, optimal_policy
from offcal.data import dataset_rng, sample_trajectories, transition_counts
from offcal.exact import greedy_policy, optimal_q_finite, policy_value
from offcal.mdp import FiniteMDP
from offcal.posterior import batched_policy_values, sample_posterior_kernels

# ---- Section 1.6: the discounted-Q reference policy is not the maximiser of J_H ----


def _two_state(horizon: int, stay: float = 0.6) -> FiniteMDP:
    """State 0: action 0 pays ``stay`` and stays; action 1 pays 0 and moves to state 1, which
    pays 1 under both actions and is absorbing."""
    P = np.zeros((2, 2, 2))
    P[0, 0, 0] = 1.0
    P[0, 1, 1] = 1.0
    P[1, :, 1] = 1.0
    R = np.array([[stay, 0.0], [1.0, 1.0]])
    return FiniteMDP(P, R, np.array([1.0, 0.0]), 0.9, horizon, name="two-state")


def test_reference_policy_differs_from_the_optimum_at_the_study_horizon():
    """At the study's own gamma = 0.9 and H = 50: staying is worth 8.999 discounted and 8.9526
    over 50 steps, moving 9.000 and 8.9485, so the discounted greedy policy moves while staying
    maximises J_50."""
    mdp = _two_state(horizon=50, stay=0.8999)
    pi_star = optimal_policy(mdp)
    pi_h = greedy_policy(mdp, optimal_q_finite(mdp))
    assert pi_star[0, 1] == 1.0 and pi_h[0, 0] == 1.0
    stay, move = np.eye(2)[[0, 0]], np.eye(2)[[1, 1]]
    assert policy_value(mdp, stay) == pytest.approx(0.8999 * (1 - 0.9**50) / 0.1)
    assert policy_value(mdp, move) == pytest.approx(0.9 * (1 - 0.9**49) / 0.1)
    assert policy_value(mdp, stay) == pytest.approx(8.952621, abs=1e-6)
    assert policy_value(mdp, move) == pytest.approx(8.948462, abs=1e-6)
    assert policy_value(mdp, pi_star) < policy_value(mdp, pi_h)


def test_reference_policy_differs_from_the_finite_horizon_optimum():
    mdp = _two_state(horizon=2)
    pi_star = optimal_policy(mdp)  # greedy for the discounted infinite-horizon Q*
    pi_h = greedy_policy(mdp, optimal_q_finite(mdp))  # greedy for H steps to go
    assert pi_star[0, 1] == 1.0 and pi_h[0, 0] == 1.0
    # J_2(pi*) = 0 + 0.9 * 1 = 0.9 < J_2(pi_H) = 0.6 + 0.9 * 0.6 = 1.14
    assert policy_value(mdp, pi_star) == pytest.approx(0.9)
    assert policy_value(mdp, pi_h) == pytest.approx(1.14)


def test_the_two_agree_when_the_stay_reward_is_far_from_the_threshold():
    mdp = _two_state(horizon=50)
    pi_h = greedy_policy(mdp, optimal_q_finite(mdp))
    assert pi_h[0, 1] == 1.0 and optimal_policy(mdp)[0, 1] == 1.0


# ---- Section 1.6: Propositions 7 and 7a (exact miss rate, when the improvement is constant) ----


def test_improvement_at_the_two_vertex_kernels_has_the_stated_closed_form():
    rng = np.random.default_rng(0)
    S, A, gamma, H = 5, 3, 0.9, 7
    R = rng.uniform(size=(S, A))
    rho0 = np.full(S, 1.0 / S)
    pi_b = rng.dirichlet(np.ones(A), size=S)
    pi_c = np.eye(A)[rng.integers(0, A, S)]
    g = ((pi_c - pi_b) * R).sum(axis=1)
    c_h = sum(gamma**t for t in range(H))

    def delta(P):
        m = FiniteMDP(P, R, rho0, gamma, H)
        return policy_value(m, pi_c) - policy_value(m, pi_b)

    loops = np.zeros((S, A, S))
    for s in range(S):
        loops[s, :, s] = 1.0
    assert delta(loops) == pytest.approx(c_h * rho0 @ g)
    for star in range(S):
        sink = np.zeros((S, A, S))
        sink[:, :, star] = 1.0
        assert delta(sink) == pytest.approx(rho0 @ g + gamma * (c_h - 1.0) / gamma * g[star])
    assert np.ptp(g) > 0  # so the improvement is not constant in the kernel


def test_uniform_candidate_at_epsilon_one_gives_a_constant_improvement_and_no_miss():
    """Proposition 7a(b): with a uniform behaviour policy a uniform candidate has improvement 0
    under every kernel, so every posterior value equals the truth and the strict miss cannot
    occur; the exact miss rate is k/(M + 1)(1 - q), not k/(M + 1)."""
    i = len(cf.EPS_GRID) - 1
    assert cf.EPS_GRID[i] == 1.0
    env = cf.environment("SG4", i, 0, 0)
    pi_b = behaviour_policy(env.pi_ref, env.mdp, 1.0)
    assert np.allclose(pi_b, 1.0 / 3)
    data = sample_trajectories(env.mdp, pi_b, cf.N_GRID[0], dataset_rng(7, i, 0, 0))
    problem = make_problem(env.mdp, pi_b)
    deltas = np.array([0.01, 0.05, 0.1, 0.2])
    lb = DirichletPosterior().lower_bounds(problem, data, data, pi_b.copy(), deltas,
                                           np.random.default_rng(0))
    truth = policy_value(env.mdp, pi_b) - policy_value(env.mdp, pi_b)
    assert truth == 0.0 and np.all(lb == 0.0) and not np.any(truth < lb)


def test_non_uniform_candidate_at_epsilon_one_has_a_non_constant_improvement():
    """Proposition 7a(b), converse: if the candidate is not uniform in some state the
    improvement is not constant, and the posterior values are distinct."""
    i = len(cf.EPS_GRID) - 1
    env = cf.environment("SG4", i, 1, 3)
    pi_b = behaviour_policy(env.pi_ref, env.mdp, 1.0)
    data = sample_trajectories(env.mdp, pi_b, cf.N_GRID[1], dataset_rng(7, i, 1, 3))
    pi_c = pi_b.copy()
    pi_c[4] = np.array([1.0, 0.0, 0.0])  # greedy in one state only
    K = sample_posterior_kernels(transition_counts(data, 15, 3), 1.0, 1999,
                                 np.random.default_rng(3))
    z = batched_policy_values(K, env.mdp, pi_c) - batched_policy_values(K, env.mdp, pi_b)
    assert len(np.unique(z)) == 1999


def test_improvement_is_not_constant_below_epsilon_one():
    """Proposition 7a(a): for every epsilon < 1 the behaviour policy differs from each element
    of the finite candidate set in every state, almost surely; checked on the drawn reference
    policies of G4's law, against every policy that is uniform on a subset of actions."""
    subsets = [np.array(m, dtype=float) for m in
               [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]]
    subsets = [m / m.sum() for m in subsets]
    for i, eps in enumerate(cf.EPS_GRID[:-1]):
        for r in range(20):
            env = cf.environment("SG4", i, 0, r)
            pi_b = behaviour_policy(env.pi_ref, env.mdp, eps)
            gap = min(np.abs(pi_b - m).max(axis=1).min() for m in subsets)
            assert gap > 1e-6, (eps, r)


def test_recorded_epsilon_one_datasets_have_no_constant_improvement():
    """The observed q of Proposition 7: no recorded dataset of the epsilon = 1 cell of a G4 arm
    has a zero improvement. Checked on the committed reproduction subset, and on all 4,000
    datasets per arm when the raw results are present."""
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    rows = list(csv.DictReader(open(root / "tests/fixtures/confirmatory_subset.csv")))
    sub = [r for r in rows if r["family"].startswith("G4") and float(r["eps"]) == 1.0]
    assert sub and all(abs(float(r["delta_true"])) > 0.1 * float(r["value_range"]) for r in sub)
    for arm in ("G4", "G4c0.1", "G4c10"):
        path = root / f"results/raw/conf_{arm}_e5.csv"
        if not path.exists():
            continue
        full = [r for r in csv.DictReader(open(path)) if r["method"] == "posterior"]
        assert len(full) == 4000
        assert min(abs(float(r["delta_true"])) / float(r["value_range"]) for r in full) > 0.3


# ---- Section 3.4: variance inflation cannot fix a zero spread ----


def test_inflation_cannot_push_the_miss_rate_below_the_zero_spread_mass():
    rng = np.random.default_rng(1)
    n, p0, z = 400_000, 0.08, norm.ppf(0.95)
    gap = rng.uniform(size=n) < p0  # all members share the same gap: spread 0, error b > 0
    a = np.where(gap, 0.5, rng.normal(size=n))
    s = np.where(gap, 0.0, np.sqrt(rng.chisquare(9, size=n) / 9))
    rates = [np.mean(a > c * z * s) for c in (1, 2, 4, 8, 16)]
    assert all(x >= y for x, y in zip(rates, rates[1:], strict=False))
    assert rates[-1] == pytest.approx(p0, abs=4 * np.sqrt(p0 / n))
    assert min(rates) > 0.05  # above delta for every inflation


# ---- Section 8: partial conjunction under composite nulls ----


def _classify_below(k, n, tau=0.10):
    """Upper end of the 95% Clopper-Pearson interval below tau."""
    from scipy.stats import beta
    hi = np.where(k == n, 1.0, beta.ppf(0.975, k + 1, n - k))
    return hi < tau


def test_majority_rule_can_exceed_its_equal_rate_error_under_a_composite_null():
    # two families far below 0.10 and three at 0.10: at most 2 below, so 'at least 3 below' is
    # false; the majority rule errs when any of the three is classified below
    rng = np.random.default_rng(2)
    n, reps = 5000, 200_000
    k = rng.binomial(n, 0.10, size=(reps, 3))
    wrong = _classify_below(k, n).any(axis=1)
    exact_per_family = binom.cdf(np.arange(n + 1), n, 0.10)[
        np.argmax(~_classify_below(np.arange(n + 1), n)) - 1]
    assert wrong.mean() == pytest.approx(1 - (1 - exact_per_family) ** 3, abs=0.003)
    assert wrong.mean() > 0.05


def test_partial_conjunction_keeps_its_level_under_the_same_composite_null():
    rng = np.random.default_rng(3)
    n, reps, alpha = 5000, 200_000, 0.05
    k_null = rng.binomial(n, 0.10, size=(reps, 3))
    p_null = np.where(k_null <= n * 0.10 - 1, binom.cdf(k_null, n, 0.10), 1.0)
    p_alt = np.zeros((reps, 2))  # the two families far below give p-values near 0
    ps = np.sort(np.concatenate([p_alt, p_null], axis=1), axis=1)
    reject = (5 - 3 + 1) * ps[:, 2] <= alpha
    assert reject.mean() <= alpha + 3 * np.sqrt(alpha / reps)
