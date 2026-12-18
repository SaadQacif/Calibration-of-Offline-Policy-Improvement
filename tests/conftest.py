"""Shared test fixtures: small random MDPs with fixed seeds."""

from __future__ import annotations

import numpy as np
import pytest

from offcal.mdp import FiniteMDP


def random_mdp(seed: int, n_states: int = 5, n_actions: int = 3, gamma: float = 0.9,
               horizon: int = 20, invalid_frac: float = 0.0) -> FiniteMDP:
    """Dense random MDP; optionally marks a fraction of actions invalid (never all in a state)."""
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(n_states), size=(n_states, n_actions))
    R = rng.uniform(-1.0, 1.0, size=(n_states, n_actions))
    rho0 = rng.dirichlet(np.ones(n_states))
    valid = rng.random((n_states, n_actions)) >= invalid_frac
    valid[np.arange(n_states), rng.integers(n_actions, size=n_states)] = True
    return FiniteMDP(P, R, rho0, gamma, horizon, valid, name=f"random-{seed}")


def random_policy(mdp: FiniteMDP, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.random((mdp.n_states, mdp.n_actions)) * mdp.valid
    return w / w.sum(axis=1, keepdims=True)


@pytest.fixture(params=[0, 1, 2, 3])
def seed(request) -> int:
    return request.param
