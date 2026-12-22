"""SparseMDP must give the same answers as the dense FiniteMDP in every exact routine."""

import numpy as np
import pytest
import scipy.sparse as sp

from offcal import exact
from offcal.mdp import FiniteMDP
from offcal.sparse import SparseMDP

from .conftest import random_mdp, random_policy


def random_sparse_mdp(seed, S=12, A=3, K=3, gamma=0.9, horizon=15, invalid_frac=0.3):
    """Each (s, a) row has K random successors with Dirichlet weights."""
    rng = np.random.default_rng(seed)
    succ = np.stack([[rng.choice(S, size=K, replace=False) for _ in range(A)] for _ in range(S)])
    probs = rng.dirichlet(np.ones(K), size=(S, A))
    valid = rng.random((S, A)) >= invalid_frac
    valid[np.arange(S), rng.integers(A, size=S)] = True
    return SparseMDP.from_successors(succ, probs, rng.uniform(-1, 1, (S, A)),
                                     rng.dirichlet(np.ones(S)), gamma, horizon, valid)


def test_round_trip_and_structure(seed):
    m = random_sparse_mdp(seed)
    d = m.to_dense()
    assert isinstance(d, FiniteMDP)
    back = SparseMDP.from_dense(d)
    assert (back.T != m.T).nnz == 0
    assert m.T.nnz <= 12 * 3 * 3
    succ, probs = m.row(0, 1)
    np.testing.assert_allclose(d.P[0, 1, succ], probs)
    assert probs.sum() == pytest.approx(1.0)


def test_adjoint_identity_between_expect_and_push(seed):
    m = random_sparse_mdp(seed)
    rng = np.random.default_rng(seed)
    v, w = rng.normal(size=m.n_states), rng.normal(size=(m.n_states, m.n_actions))
    assert np.sum(w * m.expect(v)) == pytest.approx(m.push(w) @ v, abs=1e-12)
    d = m.to_dense()
    np.testing.assert_allclose(m.expect(v), d.expect(v), atol=1e-14)
    np.testing.assert_allclose(m.push(w), d.push(w), atol=1e-14)
    V = rng.normal(size=(m.n_states, 4))
    np.testing.assert_allclose(m.expect(V), d.expect(V), atol=1e-14)


@pytest.mark.parametrize("gamma", [0.9, 1.0])
def test_every_exact_routine_matches_dense(seed, gamma):
    m = random_sparse_mdp(seed, gamma=gamma)
    d = m.to_dense()
    pi = random_policy(d, seed)
    for f in (exact.finite_horizon_values, exact.finite_horizon_q, exact.state_distributions,
              exact.occupancy):
        np.testing.assert_allclose(f(m, pi), f(d, pi), atol=1e-12, err_msg=f.__name__)
    assert exact.policy_value(m, pi) == pytest.approx(exact.policy_value(d, pi), abs=1e-12)
    for maximize in (True, False):
        np.testing.assert_allclose(exact.optimal_finite_horizon(m, maximize),
                                   exact.optimal_finite_horizon(d, maximize), atol=1e-12)
    np.testing.assert_allclose(exact.value_range(m), exact.value_range(d), atol=1e-12)
    if gamma < 1:
        np.testing.assert_allclose(exact.infinite_horizon_values(m, pi),
                                   exact.infinite_horizon_values(d, pi), atol=1e-10)
        np.testing.assert_allclose(exact.optimal_q_infinite(m), exact.optimal_q_infinite(d),
                                   atol=1e-10)


def test_dense_random_mdps_survive_conversion(seed):
    d = random_mdp(seed, invalid_frac=0.3)
    m = SparseMDP.from_dense(d)
    pi = random_policy(d, seed)
    assert exact.policy_value(m, pi) == pytest.approx(exact.policy_value(d, pi), abs=1e-12)


def test_memory_grows_with_nonzeros_not_with_states_squared():
    m = random_sparse_mdp(0, S=2000, A=9, K=9, invalid_frac=0.0)
    dense_bytes = 8 * 2000 * 9 * 2000
    assert m.nbytes < dense_bytes / 100


@pytest.mark.parametrize(
    "T, msg",
    [
        (np.eye(4), "scipy sparse"),
        (sp.csr_matrix(np.ones((5, 2)) / 2), r"shape \(S \* A, S\)"),
        (sp.csr_matrix(np.full((4, 2), 0.6)), "sum to 1"),
        (sp.csr_matrix(np.array([[1.5, -0.5], [0, 1], [0, 1], [1, 0]])), "negative"),
        (sp.csr_matrix(np.array([[np.nan, 1], [0, 1], [0, 1], [1, 0]])), "non-finite"),
    ],
)
def test_invalid_sparse_mdps_are_rejected(T, msg):
    with pytest.raises(ValueError, match=msg):
        SparseMDP(T, np.zeros((2, 2)), np.array([1.0, 0.0]), 0.9, 3)


def test_transition_matrix_is_read_only_and_copied():
    T = sp.csr_matrix(np.array([[1.0, 0], [0, 1], [0, 1], [1, 0]]))
    m = SparseMDP(T, np.zeros((2, 2)), np.array([1.0, 0.0]), 0.9, 3)
    T.data[:] = 0.5
    assert m.T.data.max() == 1.0
    with pytest.raises(ValueError):
        m.T.data[0] = 0.0
