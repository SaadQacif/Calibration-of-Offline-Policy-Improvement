"""Checks of the statistical facts the confirmatory protocol relies on (PREREGISTRATION.md v1.0,
§3 and §8; docs/derivations.md §6). Stand-ins only."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from offcal import confirmatory as cf
from offcal.benchmark import candidate_policy, make_problem
from offcal.certifiers import RobustModelBound
from offcal.coverage import behaviour_policy
from offcal.data import dataset_rng, sample_trajectories, transition_counts
from offcal.posterior import batched_policy_values, sample_posterior_kernels

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "confirmatory_oc.py"
_SPEC = importlib.util.spec_from_file_location("conf_oc", _PATH)
oc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(oc)


def _poisson_binomial(ps: np.ndarray) -> np.ndarray:
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for i, p in enumerate(ps, start=1):
        pmf[1:i + 1] = pmf[1:i + 1] * (1 - p) + pmf[:i] * p
        pmf[0] *= 1 - p
    return pmf


@pytest.mark.parametrize("mean,spread", [(0.10, 0.02), (0.10, 0.05), (0.11, 0.04),
                                         (0.09, 0.04), (0.12, 0.05), (0.08, 0.05)])
def test_heterogeneous_trials_err_no_more_than_the_binomial(mean, spread):
    """Hoeffding (1956, Theorem 4): with unequal miss probabilities of mean p, Pr(S >= c) is at
    most its binomial value when c >= n p + 1 and at least it when c <= n p. So a wrong
    classification is no more likely than for the binomial, and a right one, whenever its
    critical count lies at least one count from n p, no less likely."""
    n = 3600
    ps = np.r_[np.full(n // 2, mean - spread), np.full(n // 2, mean + spread)]
    x = np.arange(n + 1)
    lo, hi = oc.cp(x, n)
    het, binom = _poisson_binomial(ps), stats.binom.pmf(x, n, mean)
    above, below = lo > oc.TAU, hi < oc.TAU
    c_above, c_below = x[above].min(), x[below].max()  # above: S >= c_above; below: S <= c_below
    m = n * mean
    if c_above >= m + 1:
        assert het[above].sum() <= binom[above].sum() + 1e-12
    if c_above <= m:
        assert het[above].sum() >= binom[above].sum() - 1e-12
    if c_below <= m - 1:
        assert het[below].sum() <= binom[below].sum() + 1e-12
    if c_below >= m:
        assert het[below].sum() >= binom[below].sum() - 1e-12
    if mean == oc.TAU:  # at the tolerance both classifications are errors, and both bounds apply
        assert c_above >= m + 1 and c_below <= m - 1


def test_posterior_draws_of_the_improvement_have_no_ties():
    """Lemma 1 holds with equality when the improvement is not constant (Proposition 7a): on
    stand-in G4 datasets the 1,999 posterior values of the improvement are all distinct."""
    for i, j, r in [(0, 0, 0), (1, 0, 5), (3, 1, 7), (5, 2, 9), (2, 3, 4)]:
        env = cf.environment("SG4", i, j, r)
        pi_b = behaviour_policy(env.pi_ref, env.mdp, cf.EPS_GRID[i])
        data = sample_trajectories(env.mdp, pi_b, cf.N_GRID[j], dataset_rng(7, i, j, r))
        problem = make_problem(env.mdp, pi_b)
        pi_c = candidate_policy(problem, data.split(0.5)[0])
        K = sample_posterior_kernels(transition_counts(data, 15, 3), 1.0, 1999,
                                     np.random.default_rng(r))
        z = batched_policy_values(K, env.mdp, pi_c) - batched_policy_values(K, env.mdp, pi_b)
        assert len(np.unique(z)) == 1999


def test_robust_model_bound_misses_at_most_delta_on_a_stand_in():
    rows = [cf.run_dataset("SG2", 5, 0, r, method_list=[RobustModelBound()])[0]
            for r in range(300)]
    misses = sum(r["lb_0.05"] > r["delta_true"] for r in rows)
    assert misses <= stats.binom.ppf(0.999, 300, 0.05)
