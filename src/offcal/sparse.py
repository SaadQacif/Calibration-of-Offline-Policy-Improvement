"""MDPs with sparse transitions.

The dense (S, A, S) array of :class:`offcal.mdp.FiniteMDP` needs 8 S^2 A bytes, which is 2.2 GB
for tic-tac-toe (5,478 states, 9 actions) even though each (s, a) row has at most 9 successors.
:class:`SparseMDP` stores the kernel as a CSR matrix T of shape (S * A, S), row ``s * A + a``
holding P(. | s, a), so memory grows with the number of non-zero transitions. Every routine in
:mod:`offcal.exact` accepts either type through the :class:`offcal.mdp.TabularMDP` interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .mdp import ATOL, FiniteMDP, discount_mass, validate_common, validate_entry_reward


def _readonly_csr(T: sp.csr_matrix) -> sp.csr_matrix:
    T = T.copy()
    for arr in (T.data, T.indices, T.indptr):
        arr.setflags(write=False)
    return T


@dataclass(frozen=True, eq=False)
class SparseMDP:
    T: sp.csr_matrix
    R: np.ndarray
    rho0: np.ndarray
    gamma: float
    horizon: int
    valid: np.ndarray = None  # type: ignore[assignment]
    name: str = field(default="", compare=False)
    entry_reward: np.ndarray | None = None  # see offcal.mdp.validate_entry_reward

    def __post_init__(self) -> None:
        if not sp.issparse(self.T):
            raise ValueError("T must be a scipy sparse matrix of shape (S * A, S)")
        T = sp.csr_matrix(self.T, dtype=np.float64)
        T.sum_duplicates()
        T.eliminate_zeros()
        T.sort_indices()
        S = T.shape[1]
        if S == 0 or T.shape[0] % S != 0:
            raise ValueError(f"T must have shape (S * A, S), got {T.shape}")
        A = T.shape[0] // S
        R, rho0, gamma, horizon, valid = validate_common(S, A, self.R, self.rho0, self.gamma,
                                                         self.horizon, self.valid)
        if not np.all(np.isfinite(T.data)):
            raise ValueError("T contains non-finite values")
        if np.any(T.data < 0):
            raise ValueError("T has negative entries")
        if not np.allclose(np.asarray(T.sum(axis=1)).ravel(), 1.0, atol=ATOL, rtol=0):
            raise ValueError("every row of T (one (s, a) pair) must sum to 1")
        object.__setattr__(self, "T", _readonly_csr(T))
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "rho0", rho0)
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "entry_reward", validate_entry_reward(self.entry_reward, S))

    @property
    def n_states(self) -> int:
        return self.T.shape[1]

    @property
    def n_actions(self) -> int:
        return self.T.shape[0] // self.T.shape[1]

    @property
    def discount_mass(self) -> float:
        return discount_mass(self.gamma, self.horizon)

    @property
    def nbytes(self) -> int:
        """Memory used by the transition matrix."""
        return int(self.T.data.nbytes + self.T.indices.nbytes + self.T.indptr.nbytes)

    def expect(self, v: np.ndarray) -> np.ndarray:
        """E[v(s') | s, a], shape (S, A) + v.shape[1:]."""
        v = np.asarray(v, dtype=np.float64)
        return np.asarray(self.T @ v).reshape(self.n_states, self.n_actions, *v.shape[1:])

    def push(self, w: np.ndarray) -> np.ndarray:
        """Next-state mass sum_{s,a} w(s, a) P(s' | s, a), shape (S,)."""
        return np.asarray(self.T.T @ np.asarray(w, dtype=np.float64).ravel()).ravel()

    def row(self, s: int, a: int) -> tuple[np.ndarray, np.ndarray]:
        """(successor states, probabilities) of P(. | s, a)."""
        r = s * self.n_actions + a
        lo, hi = self.T.indptr[r], self.T.indptr[r + 1]
        return self.T.indices[lo:hi], self.T.data[lo:hi]

    def to_dense(self) -> FiniteMDP:
        P = self.T.toarray().reshape(self.n_states, self.n_actions, self.n_states)
        return FiniteMDP(P, self.R, self.rho0, self.gamma, self.horizon, self.valid, self.name,
                         self.entry_reward)

    @classmethod
    def from_dense(cls, mdp: FiniteMDP) -> SparseMDP:
        T = sp.csr_matrix(mdp.P.reshape(mdp.n_states * mdp.n_actions, mdp.n_states))
        return cls(T, mdp.R, mdp.rho0, mdp.gamma, mdp.horizon, mdp.valid, mdp.name,
                   mdp.entry_reward)

    @classmethod
    def from_successors(cls, successors: np.ndarray, probs: np.ndarray, R, rho0, gamma,
                        horizon, valid=None, name: str = "") -> SparseMDP:
        """Build from fixed-width successor lists: ``successors[s, a, j]`` with probability
        ``probs[s, a, j]`` (zero-probability padding is dropped)."""
        successors = np.asarray(successors)
        probs = np.asarray(probs, dtype=np.float64)
        if successors.shape != probs.shape or successors.ndim != 3:
            raise ValueError("successors and probs must have the same shape (S, A, K)")
        S, A, K = successors.shape
        rows = np.repeat(np.arange(S * A), K)
        T = sp.csr_matrix((probs.ravel(), (rows, successors.ravel())), shape=(S * A, S))
        return cls(T, R, rho0, gamma, horizon, valid, name)
