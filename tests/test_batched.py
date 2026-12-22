import numpy as np
import pytest

from offcal.exact import check_policies, policy_value, policy_values
from offcal.sparse import SparseMDP

from .conftest import random_mdp, random_policy
from .test_sparse import random_sparse_mdp


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_batched_values_equal_the_loop(seed, storage):
    m = random_mdp(seed, invalid_frac=0.3) if storage == "dense" else random_sparse_mdp(seed)
    pis = np.stack([random_policy(m, seed * 100 + k) for k in range(17)])
    loop = np.array([policy_value(m, p) for p in pis])
    np.testing.assert_allclose(policy_values(m, pis), loop, atol=1e-12)


def test_single_policy_and_gamma_one():
    m = random_sparse_mdp(5, gamma=1.0, horizon=9)
    pi = random_policy(m, 5)
    assert policy_values(m, pi[None])[0] == pytest.approx(policy_value(m, pi), abs=1e-12)


def test_dense_and_sparse_batches_agree():
    m = random_sparse_mdp(3)
    pis = np.stack([random_policy(m, k) for k in range(5)])
    np.testing.assert_allclose(policy_values(m, pis), policy_values(m.to_dense(), pis),
                               atol=1e-12)
    assert isinstance(SparseMDP.from_dense(m.to_dense()), SparseMDP)


def test_check_policies_rejects_bad_stacks():
    m = random_mdp(0, invalid_frac=0.4)
    good = np.stack([random_policy(m, k) for k in range(3)])
    check_policies(m, good)
    with pytest.raises(ValueError, match="shape"):
        check_policies(m, good[0])
    bad = good.copy()
    bad[1, 0] *= 2
    with pytest.raises(ValueError, match="sum to 1"):
        check_policies(m, bad)
    bad = good.copy()
    s, a = np.argwhere(~m.valid)[0]
    bad[2, s] = 0
    bad[2, s, a] = 1
    with pytest.raises(ValueError, match="invalid action"):
        check_policies(m, bad)
    with pytest.raises(ValueError, match="non-negative"):
        check_policies(m, -good)
