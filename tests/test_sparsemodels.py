"""The sparse model path (offcal.sparsemodels) gives the dense path's values on development
families, from the same random draws; and it runs at the size of G1 without dense arrays."""

import numpy as np
import pytest
import scipy.sparse as sp

from offcal import runner, sparsemodels
from offcal.benchmark import candidate_policy, empirical_mdp, make_problem
from offcal.certifiers import (
    DirichletPosterior,
    EnsembleLCB,
    ModelBootstrap,
    RobustModelBound,
)
from offcal.constructive import SimulationCalibratedEnsemble, UniformRobustCertificate
from offcal.coverage import behaviour_policy
from offcal.data import sample_trajectories, transition_counts
from offcal.exact import policy_value
from offcal.parts import EPS_GRID, N_GRID
from offcal.sparse import SparseMDP

DELTAS = np.array([0.01, 0.05, 0.1])
CASES = [("F1", 1, 1, 7), ("F2", 0, 2, 3), ("F3", 2, 0, 11), ("L1", 3, 1, 5)]


def _case(family, e, j, r):
    mdp, _ = runner.family_mdp(family, r, 1000)
    eps, n = EPS_GRID[e], N_GRID[j]
    data = runner.dataset(family, e, eps, j, n, r, 1000)
    pi_b = behaviour_policy(runner._facts(mdp).pi_ref, mdp, eps)
    problem = make_problem(mdp, pi_b)
    cand, cert = data.split(0.5)
    return mdp, problem, data, cand, cert


def _both(monkeypatch, fn):
    """fn() with the dense path, then with the sparse path forced; same seeds both times."""
    dense = fn()
    monkeypatch.setattr(sparsemodels, "DENSE_MAX_STATES", 0)
    sparse = fn()
    monkeypatch.setattr(sparsemodels, "DENSE_MAX_STATES", 100)
    return dense, sparse


@pytest.mark.parametrize("case", CASES)
def test_candidate_and_model_match(monkeypatch, case):
    mdp, problem, data, cand, cert = _case(*case)
    a, b = _both(monkeypatch, lambda: candidate_policy(problem, cand))
    assert np.array_equal(a, b)
    S, A = problem.n_states, problem.n_actions

    def model_values():
        counts = transition_counts(data, S, A)
        m = empirical_mdp(problem, counts)
        return policy_value(m, a), policy_value(m, problem.pi_b)

    dv, sv = _both(monkeypatch, model_values)
    assert np.allclose(dv, sv, rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("method", [ModelBootstrap(n_boot=300), EnsembleLCB(shared_target=True),
                                    EnsembleLCB(shared_target=False), RobustModelBound()],
                         ids=lambda m: m.name)
def test_track_a_bounds_match(monkeypatch, case, method):
    mdp, problem, data, cand, cert = _case(*case)
    pi_c = candidate_policy(problem, cand)
    width = runner._facts(mdp).value_hi - runner._facts(mdp).value_lo
    a, b = _both(monkeypatch, lambda: method.lower_bounds(
        problem, cert, data, pi_c, DELTAS, np.random.default_rng(42)))
    assert np.allclose(a, b, rtol=0, atol=1e-10 * width)


@pytest.mark.parametrize("case", CASES[:2])
def test_constructive_methods_match(monkeypatch, case):
    mdp, problem, data, cand, cert = _case(*case)
    width = runner._facts(mdp).value_hi - runner._facts(mdp).value_lo
    (pa, la), (pb, lb) = _both(monkeypatch, lambda: UniformRobustCertificate().fit(
        problem, data, DELTAS, np.random.default_rng(1)))
    assert np.array_equal(pa, pb) and np.allclose(la, lb, rtol=0, atol=1e-10 * width)
    m12 = SimulationCalibratedEnsemble(n_sim=4)
    pi_c = candidate_policy(problem, cand)
    a, b = _both(monkeypatch, lambda: m12.lower_bounds(problem, cert, data, pi_c, DELTAS,
                                                       np.random.default_rng(3)))
    assert np.allclose(a, b, rtol=0, atol=1e-10 * width, equal_nan=True)


@pytest.mark.parametrize("case", CASES)
def test_posterior_chunks_and_full_support_match(monkeypatch, case):
    mdp, problem, data, cand, cert = _case(*case)
    pi_c = candidate_policy(problem, cand)
    width = runner._facts(mdp).value_hi - runner._facts(mdp).value_lo
    post = DirichletPosterior(n_samples=399)
    dense, chunked = _both(monkeypatch, lambda: post.lower_bounds(
        problem, cert, data, pi_c, DELTAS, np.random.default_rng(9)))
    assert np.allclose(dense, chunked, rtol=0, atol=1e-10 * width)
    # a known support that allows every next state draws exactly the dense posterior's gammas
    S, A = problem.n_states, problem.n_actions
    full = sp.csr_matrix(np.ones((S * A, S), dtype=bool))
    jc, jb = sparsemodels.posterior_values_known_support(
        sparsemodels.sparse_counts(data, S, A), full, 1.0, 399, problem, [pi_c, problem.pi_b],
        np.random.default_rng(9))
    from offcal.certifiers import order_statistic_bounds

    assert np.allclose(order_statistic_bounds(jc - jb, DELTAS), dense, rtol=0,
                       atol=1e-10 * width)


def test_l1_worst_expectation_sparse_matches_dense():
    from offcal.certifiers import l1_worst_expectation

    rng = np.random.default_rng(0)
    S, A = 12, 3
    for _ in range(20):
        P = rng.dirichlet(np.ones(S) * 0.3, size=(S, A))
        P[P < 0.05] = 0.0
        P /= P.sum(axis=-1, keepdims=True)
        w = rng.normal(size=S)
        w[3] = w[7] = w.min() - 1.0  # a tie for the smallest value
        radius = rng.uniform(0.0, 2.0, size=(S, A))
        dense = l1_worst_expectation(P, radius, w)
        sparse = sparsemodels.l1_worst_expectation_sparse(
            sp.csr_matrix(P.reshape(S * A, S)), radius.ravel(), w).reshape(S, A)
        assert np.allclose(dense, sparse, rtol=0, atol=1e-12)


def _large_sparse_mdp(S=3381, A=9, k=3, seed=0):
    """A random sparse MDP of G1's size (not G1): gamma = 1, H = 9."""
    rng = np.random.default_rng(seed)
    succ = rng.integers(0, S, size=(S, A, k))
    probs = rng.dirichlet(np.ones(k), size=(S, A))
    R = rng.uniform(-1, 1, size=(S, A))
    return SparseMDP.from_successors(succ, probs, R, np.full(S, 1.0 / S), 1.0, 9)


def test_g1_sized_mdp_runs_without_dense_arrays():
    mdp = _large_sparse_mdp()
    S, A = mdp.n_states, mdp.n_actions
    pi_b = np.full((S, A), 1.0 / A)
    problem = make_problem(mdp, pi_b, known_support=True)
    data = sample_trajectories(mdp, pi_b, 1000, np.random.default_rng(0))
    cand, cert = data.split(0.5)
    pi_c = candidate_policy(problem, cand)
    rng = np.random.default_rng(1)
    for method in (ModelBootstrap(n_boot=200), DirichletPosterior(n_samples=199),
                   EnsembleLCB(shared_target=True),
                   EnsembleLCB(shared_target=False), RobustModelBound()):
        lb = method.lower_bounds(problem, cert, data, pi_c, DELTAS, rng)
        assert lb.shape == DELTAS.shape and not np.any(np.isnan(lb))
    # the posterior's kernels put mass only on the known support
    (jc,) = sparsemodels.posterior_values_known_support(
        sparsemodels.sparse_counts(data, S, A), problem.support, 1.0, 50, problem,
        [problem.pi_b], np.random.default_rng(2))
    assert jc.shape == (50,) and np.all(np.isfinite(jc))
