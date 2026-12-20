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

import numpy as np

ATOL = 1e-10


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

    def __post_init__(self) -> None:
        P = np.asarray(self.P, dtype=np.float64)
        R = np.asarray(self.R, dtype=np.float64)
        rho0 = np.asarray(self.rho0, dtype=np.float64)
        if P.ndim != 3 or P.shape[0] != P.shape[2]:
            raise ValueError(f"P must have shape (S, A, S), got {P.shape}")
        S, A, _ = P.shape
        if S == 0 or A == 0:
            raise ValueError("MDP needs at least one state and one action")
        if R.shape != (S, A):
            raise ValueError(f"R must have shape {(S, A)}, got {R.shape}")
        if rho0.shape != (S,):
            raise ValueError(f"rho0 must have shape {(S,)}, got {rho0.shape}")
        for name, x in (("P", P), ("R", R), ("rho0", rho0)):
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{name} contains non-finite values")
        if np.any(P < 0):
            raise ValueError("P has negative entries")
        if not np.allclose(P.sum(axis=2), 1.0, atol=ATOL, rtol=0):
            raise ValueError("every row P[s, a, :] must sum to 1")
        if np.any(rho0 < 0) or not np.isclose(rho0.sum(), 1.0, atol=ATOL, rtol=0):
            raise ValueError("rho0 must be a probability distribution")
        gamma = float(self.gamma)
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
        if isinstance(self.horizon, bool) or int(self.horizon) != self.horizon:
            raise ValueError(f"horizon must be an integer, got {self.horizon!r}")
        if int(self.horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        valid = np.ones((S, A), dtype=bool) if self.valid is None else np.asarray(self.valid)
        if valid.shape != (S, A) or valid.dtype != bool:
            raise ValueError(f"valid must be a boolean array of shape {(S, A)}")
        if not np.all(valid.any(axis=1)):
            raise ValueError("every state needs at least one valid action")
        object.__setattr__(self, "P", _readonly(P))
        object.__setattr__(self, "R", _readonly(R))
        object.__setattr__(self, "rho0", _readonly(rho0))
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "horizon", int(self.horizon))
        object.__setattr__(self, "valid", _readonly(valid))

    @property
    def n_states(self) -> int:
        return self.P.shape[0]

    @property
    def n_actions(self) -> int:
        return self.P.shape[1]

    @property
    def discount_mass(self) -> float:
        """sum_{t<H} gamma^t, the normaliser of the discounted occupancy."""
        if self.gamma == 1.0:
            return float(self.horizon)
        return float((1.0 - self.gamma**self.horizon) / (1.0 - self.gamma))


def check_policy(mdp: FiniteMDP, pi: np.ndarray, atol: float = ATOL) -> np.ndarray:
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


def uniform_policy(mdp: FiniteMDP) -> np.ndarray:
    """Uniform distribution over the valid actions of every state."""
    v = mdp.valid.astype(np.float64)
    return _readonly(v / v.sum(axis=1, keepdims=True))


def deterministic_policy(mdp: FiniteMDP, actions: np.ndarray) -> np.ndarray:
    """Policy that plays ``actions[s]`` in state ``s`` with probability 1."""
    actions = np.asarray(actions)
    if actions.shape != (mdp.n_states,):
        raise ValueError(f"actions must have shape {(mdp.n_states,)}")
    pi = np.zeros((mdp.n_states, mdp.n_actions))
    pi[np.arange(mdp.n_states), actions] = 1.0
    return check_policy(mdp, pi)


def mixture_policy(mdp: FiniteMDP, pi_ref: np.ndarray, eps: float) -> np.ndarray:
    """Behaviour policy of the study: (1 - eps) * pi_ref + eps * uniform over valid actions."""
    if not 0.0 <= eps <= 1.0:
        raise ValueError(f"eps must lie in [0, 1], got {eps}")
    pi_ref = check_policy(mdp, pi_ref)
    return check_policy(mdp, (1.0 - eps) * pi_ref + eps * uniform_policy(mdp))
