import numpy as np
import pytest

from offcal.mdp import (
    FiniteMDP,
    check_policy,
    deterministic_policy,
    mixture_policy,
    uniform_policy,
)

from .conftest import random_mdp


def tiny(**overrides):
    kw = dict(
        P=np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]]),
        R=np.array([[0.0, 1.0], [0.0, 0.0]]),
        rho0=np.array([1.0, 0.0]),
        gamma=0.9,
        horizon=3,
    )
    kw.update(overrides)
    return FiniteMDP(**kw)


def test_valid_construction_and_properties():
    m = tiny()
    assert (m.n_states, m.n_actions) == (2, 2)
    assert m.valid.all()
    assert m.discount_mass == pytest.approx(1 + 0.9 + 0.81)
    assert tiny(gamma=1.0).discount_mass == 3.0


def test_arrays_are_copied_and_read_only():
    P = np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]])
    m = tiny(P=P)
    P[0, 0, 0] = 0.5  # mutating the caller's array must not reach the MDP
    assert m.P[0, 0, 0] == 1.0
    with pytest.raises(ValueError):
        m.P[0, 0, 0] = 0.0


@pytest.mark.parametrize(
    "overrides, msg",
    [
        (dict(P=np.ones((2, 2))), "shape"),
        (dict(P=np.full((2, 2, 2), 0.6)), "sum to 1"),
        (dict(P=np.array([[[1.5, -0.5], [0, 1]], [[0, 1], [0, 1]]])), "negative"),
        (dict(R=np.zeros((2, 3))), "R must have shape"),
        (dict(R=np.array([[np.nan, 0], [0, 0]])), "non-finite"),
        (dict(rho0=np.array([0.5, 0.6])), "probability distribution"),
        (dict(rho0=np.array([1.0])), "rho0 must have shape"),
        (dict(gamma=0.0), "gamma"),
        (dict(gamma=1.1), "gamma"),
        (dict(horizon=0), "horizon"),
        (dict(horizon=2.5), "integer"),
        (dict(horizon=True), "integer"),
        (dict(valid=np.array([[True, True], [False, False]])), "at least one valid"),
        (dict(valid=np.ones((2, 2))), "boolean"),
    ],
)
def test_invalid_mdps_are_rejected(overrides, msg):
    with pytest.raises(ValueError, match=msg):
        tiny(**overrides)


def test_check_policy_rejects_bad_policies():
    m = tiny(valid=np.array([[True, False], [True, True]]))
    with pytest.raises(ValueError, match="shape"):
        check_policy(m, np.ones((2, 3)) / 3)
    with pytest.raises(ValueError, match="sum to 1"):
        check_policy(m, np.array([[0.5, 0.0], [0.5, 0.4]]))
    with pytest.raises(ValueError, match="non-negative"):
        check_policy(m, np.array([[1.2, -0.2], [0.5, 0.5]]))
    with pytest.raises(ValueError, match="invalid action"):
        check_policy(m, np.array([[0.5, 0.5], [0.5, 0.5]]))
    ok = check_policy(m, np.array([[1.0, 0.0], [0.3, 0.7]]))
    assert not ok.flags.writeable


def test_uniform_respects_valid_actions():
    m = random_mdp(0, n_states=6, n_actions=4, invalid_frac=0.5)
    u = uniform_policy(m)
    check_policy(m, u)
    for s in range(m.n_states):
        k = m.valid[s].sum()
        np.testing.assert_allclose(u[s][m.valid[s]], 1.0 / k)


def test_deterministic_and_mixture_policies():
    m = tiny()
    d = deterministic_policy(m, np.array([1, 0]))
    np.testing.assert_array_equal(d, [[0, 1], [1, 0]])
    mix = mixture_policy(m, d, 0.2)
    np.testing.assert_allclose(mix, [[0.1, 0.9], [0.9, 0.1]])
    np.testing.assert_allclose(mixture_policy(m, d, 0.0), d)
    np.testing.assert_allclose(mixture_policy(m, d, 1.0), uniform_policy(m))
    with pytest.raises(ValueError):
        mixture_policy(m, d, 1.5)
