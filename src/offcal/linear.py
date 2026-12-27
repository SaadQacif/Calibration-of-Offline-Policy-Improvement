"""Linear MDPs with known features (family L1) and bootstrapped linear fitted-Q evaluation
(method 13); preregistration §5a, roadmap step 13.

In a linear MDP, P(. | s, a) = sum_k phi_k(s, a) mu_k and R(s, a) = phi(s, a) . theta. The MDP is
still finite, so every value is exact (the tabular core); the features phi are what a
function-approximation method is given.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .benchmark import Problem
from .certifiers import order_statistic_bounds
from .data import Trajectories, dataset_rng
from .families import GAMMA, HORIZON
from .mdp import FiniteMDP

L1_STREAM = 4  # generator stream of L1; distinct from F1's (1)


@dataclass(frozen=True, eq=False)
class LinearMDP(FiniteMDP):
    """A FiniteMDP that also carries its feature map phi, shape (S, A, d)."""

    features: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        super().__post_init__()
        phi = np.asarray(self.features, dtype=np.float64)
        if phi.ndim != 3 or phi.shape[:2] != self.P.shape[:2]:
            raise ValueError("features must have shape (S, A, d)")
        phi = phi.copy()
        phi.setflags(write=False)
        object.__setattr__(self, "features", phi)


def linear_mdp(seed: int, n_states: int = 60, n_actions: int = 4, dim: int = 6,
               mu_concentration: float = 0.1, phi_concentration: float = 0.3,
               stream: int = L1_STREAM, gamma: float = GAMMA,
               horizon: int = HORIZON) -> LinearMDP:
    """Random linear MDP: mu_k ~ Dirichlet(mu_concentration) on S, phi(s, a) ~
    Dirichlet(phi_concentration) on the d-simplex, theta_k ~ U[0, 1], uniform start."""
    rng = dataset_rng(stream, seed)
    mu = rng.dirichlet(np.full(n_states, mu_concentration), size=dim)
    phi = rng.dirichlet(np.full(dim, phi_concentration), size=(n_states, n_actions))
    theta = rng.uniform(0.0, 1.0, size=dim)
    P = phi @ mu
    P /= P.sum(axis=2, keepdims=True)  # exact in real arithmetic; removes rounding drift
    R = phi @ theta
    rho0 = np.full(n_states, 1.0 / n_states)
    return LinearMDP(P, R, rho0, gamma, horizon, name=f"L1[{seed}]", features=phi)


def l1(seed: int) -> LinearMDP:
    """L1: |S| = 60, |A| = 4, d = 6 (preregistration §5a)."""
    return linear_mdp(seed)


def fqe_statistics(features: np.ndarray, traj: Trajectories, pis: list[np.ndarray]):
    """Per-trajectory sufficient statistics of linear fitted-Q evaluation.

    Returns (A, c, D): A[j] = sum_t x x^T, c[j] = sum_t x r and D[p][j] = sum_t x psi_p^T over
    the steps of trajectory j, with x = phi(s_t, a_t) and psi_p the expected next feature under
    policy p, sum_a' pi_p(a' | s_{t+1}) phi(s_{t+1}, a'). A weighted regression over any multiset
    of trajectories is a weighted sum of these."""
    s, a, s2 = traj.states[:, :-1], traj.actions, traj.states[:, 1:]
    x = features[s, a]  # (n, H, d)
    A = np.einsum("nti,ntj->nij", x, x)
    c = np.einsum("nti,nt->ni", x, traj.rewards)
    D = []
    for pi in pis:
        psi = np.einsum("nta,ntad->ntd", pi[s2], features[s2])
        D.append(np.einsum("nti,ntj->nij", x, psi))
    return A, c, D


def fqe_values(features: np.ndarray, rho0: np.ndarray, gamma: float, horizon: int,
               pis: list[np.ndarray], A: np.ndarray, c: np.ndarray, D: list[np.ndarray],
               ridge: float) -> np.ndarray:
    """J estimates of each policy from (possibly batched) summed statistics.

    A has shape (..., d, d), c (..., d), each D[p] (..., d, d). For t = H-1, ..., 0 the weights
    solve (A + ridge I) w_t = c + gamma D w_{t+1}, with w_H = 0. Returns shape (len(pis), ...)."""
    d = A.shape[-1]
    G = A + ridge * np.eye(d)
    out = []
    for pi, Dp in zip(pis, D, strict=True):
        start = np.einsum("s,sa,sad->d", rho0, pi, features)
        w = np.zeros(c.shape)
        for _ in range(horizon):
            w = np.linalg.solve(G, (c + gamma * np.einsum("...ij,...j->...i", Dp, w))[..., None])
            w = w[..., 0]
        out.append(w @ start)
    return np.array(out)


@dataclass(frozen=True)
class BootstrapFQE:
    """Method 13: finite-horizon linear fitted-Q evaluation of pi_c and pi_b on the certification
    split, with ridge penalty 1e-6 x (number of transitions); the bound is the lower order
    statistic of Delta over B resamples of whole trajectories (Hao et al., 2021)."""

    name: str = "fqe_bootstrap"
    n_boot: int = 200
    ridge_per_transition: float = 1e-6

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        phi = problem.features
        if phi is None:
            raise ValueError("fitted-Q evaluation needs known features (family L1)")
        pis = [pi_c, problem.pi_b]
        A, c, D = fqe_statistics(phi, cert, pis)
        weights = rng.multinomial(cert.n, np.full(cert.n, 1.0 / cert.n),
                                  size=self.n_boot).astype(np.float64)
        Ab = np.einsum("bn,nij->bij", weights, A)
        cb = weights @ c
        Db = [np.einsum("bn,nij->bij", weights, Dp) for Dp in D]
        ridge = self.ridge_per_transition * cert.n * cert.horizon
        jc, jb = fqe_values(phi, problem.rho0, problem.gamma, problem.horizon, pis, Ab, cb, Db,
                            ridge)
        return order_statistic_bounds(jc - jb, deltas)
