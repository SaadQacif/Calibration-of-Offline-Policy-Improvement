"""Finite MDPs with a fixed horizon, and stochastic stationary policies over them.

An MDP here is the tuple (P, R, rho0, gamma, horizon, valid):

* ``P[s, a, s']`` transition probabilities, shape (S, A, S);
* ``R[s, a]`` expected reward, shape (S, A);
* ``rho0[s]`` initial-state distribution, shape (S,);
* ``gamma`` discount in (0, 1];
* ``horizon`` number of steps H in every trajectory (the study's target is the H-step
  discounted return, see PREREGISTRATION.md section 2);
* ``valid[s, a]`` which actions may be taken in each state (all True by default). Invalid
  actions still need a well-formed transition row, so that array code never meets NaNs, but a
  policy may not put probability on them.

A policy is an array ``pi[s, a]`` of action probabilities, one distribution per state. Every
state, including terminal ones, needs a distribution; for absorbing states any valid action
works.

All arrays are copied to float64 and made read-only on construction, so an MDP or policy cannot
change after it has been validated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

ATOL = 1e-10


class TabularMDP(Protocol):
    """What the exact routines need from an MDP, whatever its transition storage.

    Implemented by :class:`FiniteMDP` (dense array) and :class:`offcal.sparse.SparseMDP`
    (sparse matrix). ``expect(v)`` returns E[v(s') | s, a] with shape (S, A) + v.shape[1:];
    ``push(w)`` maps a mass w(s, a) on state-action pairs to the next-state mass
    sum_{s,a} w(s, a) P(s' | s, a), shape (S,).
    """

    @property
    def R(self) -> np.ndarray: ...

    @property
    def rho0(self) -> np.ndarray: ...

    @property
    def gamma(self) -> float: ...

    @property
    def horizon(self) -> int: ...

    @property
    def valid(self) -> np.ndarray: ...

    @property
    def n_states(self) -> int: ...

    @property
    def n_actions(self) -> int: ...

    @property
    def discount_mass(self) -> float: ...

    def expect(self, v: np.ndarray) -> np.ndarray: ...

    def push(self, w: np.ndarray) -> np.ndarray: ...


def validate_common(S: int, A: int, R, rho0, gamma, horizon, valid):
    """Validate and normalise the parts shared by every MDP type; returns read-only arrays."""
    if S == 0 or A == 0:
        raise ValueError("MDP needs at least one state and one action")
    R = np.asarray(R, dtype=np.float64)
    rho0 = np.asarray(rho0, dtype=np.float64)
    if R.shape != (S, A):
        raise ValueError(f"R must have shape {(S, A)}, got {R.shape}")
    if rho0.shape != (S,):
        raise ValueError(f"rho0 must have shape {(S,)}, got {rho0.shape}")
    for name, x in (("R", R), ("rho0", rho0)):
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{name} contains non-finite values")
    if np.any(rho0 < 0) or not np.isclose(rho0.sum(), 1.0, atol=ATOL, rtol=0):
        raise ValueError("rho0 must be a probability distribution")
    gamma = float(gamma)
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
    if isinstance(horizon, bool) or int(horizon) != horizon:
        raise ValueError(f"horizon must be an integer, got {horizon!r}")
    if int(horizon) < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    valid = np.ones((S, A), dtype=bool) if valid is None else np.asarray(valid)
    if valid.shape != (S, A) or valid.dtype != bool:
        raise ValueError(f"valid must be a boolean array of shape {(S, A)}")
    if not np.all(valid.any(axis=1)):
        raise ValueError("every state needs at least one valid action")
    return _readonly(R), _readonly(rho0), gamma, int(horizon), _readonly(valid)


def validate_entry_reward(entry_reward, S: int):
    """Check an optional per-state entry reward u (shape (S,)).

    R(s, a) is always the expected one-step reward and is what every exact routine uses. When u
    is given, the reward actually observed on a transition (s, a, s') is
    R(s, a) - sum_{s''} P(s'' | s, a) u(s'') + u(s'), which has expectation R(s, a). Families
    whose reward depends on where the agent lands (a goal or trap cell, the end of a game) use it
    so that logged data carry realised rewards rather than their expectation.
    """
    if entry_reward is None:
        return None
    u = np.asarray(entry_reward, dtype=np.float64)
    if u.shape != (S,) or not np.all(np.isfinite(u)):
        raise ValueError(f"entry_reward must be a finite array of shape {(S,)}")
    return _readonly(u)


def discount_mass(gamma: float, horizon: int) -> float:
    """sum_{t<H} gamma^t, the normaliser of the discounted occupancy."""
    if gamma == 1.0:
        return float(horizon)
    return float((1.0 - gamma**horizon) / (1.0 - gamma))


def _readonly(x: np.ndarray) -> np.ndarray:
    x = np.array(x, copy=True)
    x.setflags(write=False)
    return x


@dataclass(frozen=True, eq=False)
class FiniteMDP:
    P: np.ndarray
    R: np.ndarray
    rho0: np.ndarray
    gamma: float
    horizon: int
    # None at construction means every action is valid; after __post_init__ it is always an array.
    valid: np.ndarray = None  # type: ignore[assignment]
    name: str = field(default="", compare=False)
    # optional reward u(s') paid on entering s'; see validate_entry_reward
    entry_reward: np.ndarray | None = None

    def __post_init__(self) -> None:
        P = np.asarray(self.P, dtype=np.float64)
        if P.ndim != 3 or P.shape[0] != P.shape[2]:
            raise ValueError(f"P must have shape (S, A, S), got {P.shape}")
        S, A, _ = P.shape
        R, rho0, gamma, horizon, valid = validate_common(S, A, self.R, self.rho0, self.gamma,
                                                         self.horizon, self.valid)
        if not np.all(np.isfinite(P)):
            raise ValueError("P contains non-finite values")
        if np.any(P < 0):
            raise ValueError("P has negative entries")
        if not np.allclose(P.sum(axis=2), 1.0, atol=ATOL, rtol=0):
            raise ValueError("every row P[s, a, :] must sum to 1")
        object.__setattr__(self, "P", _readonly(P))
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "rho0", rho0)
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "entry_reward", validate_entry_reward(self.entry_reward, S))

    @property
    def n_states(self) -> int:
        return self.P.shape[0]

    @property
    def n_actions(self) -> int:
        return self.P.shape[1]

    @property
    def discount_mass(self) -> float:
        """sum_{t<H} gamma^t, the normaliser of the discounted occupancy."""
        return discount_mass(self.gamma, self.horizon)

    def expect(self, v: np.ndarray) -> np.ndarray:
        """E[v(s') | s, a], shape (S, A) + v.shape[1:]."""
        return np.tensordot(self.P, v, axes=([2], [0]))

    def push(self, w: np.ndarray) -> np.ndarray:
        """Next-state mass sum_{s,a} w(s, a) P(s' | s, a), shape (S,)."""
        return np.einsum("sa,sat->t", w, self.P)


def check_policy(mdp: TabularMDP, pi: np.ndarray, atol: float = ATOL) -> np.ndarray:
    """Return ``pi`` as a read-only float64 array after checking it is a valid policy.

    Raises ``ValueError`` if the shape is wrong, an entry is negative or non-finite, a row does
    not sum to 1, or probability is placed on an invalid action.
    """
    pi = np.asarray(pi, dtype=np.float64)
    if pi.shape != (mdp.n_states, mdp.n_actions):
        raise ValueError(f"policy must have shape {(mdp.n_states, mdp.n_actions)}, got {pi.shape}")
    if not np.all(np.isfinite(pi)) or np.any(pi < 0):
        raise ValueError("policy entries must be finite and non-negative")
    if not np.allclose(pi.sum(axis=1), 1.0, atol=atol, rtol=0):
        raise ValueError("every policy row must sum to 1")
    if np.any(pi[~mdp.valid] > atol):
        raise ValueError("policy puts probability on an invalid action")
    return _readonly(pi)


def uniform_policy(mdp: TabularMDP) -> np.ndarray:
    """Uniform distribution over the valid actions of every state."""
    v = mdp.valid.astype(np.float64)
    return _readonly(v / v.sum(axis=1, keepdims=True))


def deterministic_policy(mdp: TabularMDP, actions: np.ndarray) -> np.ndarray:
    """Policy that plays ``actions[s]`` in state ``s`` with probability 1."""
    actions = np.asarray(actions)
    if actions.shape != (mdp.n_states,):
        raise ValueError(f"actions must have shape {(mdp.n_states,)}")
    pi = np.zeros((mdp.n_states, mdp.n_actions))
    pi[np.arange(mdp.n_states), actions] = 1.0
    return check_policy(mdp, pi)


def mixture_policy(mdp: TabularMDP, pi_ref: np.ndarray, eps: float) -> np.ndarray:
    """Behaviour policy of the study: (1 - eps) * pi_ref + eps * uniform over valid actions."""
    if not 0.0 <= eps <= 1.0:
        raise ValueError(f"eps must lie in [0, 1], got {eps}")
    pi_ref = check_policy(mdp, pi_ref)
    return check_policy(mdp, (1.0 - eps) * pi_ref + eps * uniform_policy(mdp))
