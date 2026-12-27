"""Track B: methods that build their own policy and state their own guarantee (preregistration §5).

Implemented here: Pi_b-SPIBB (Laroche, Trichelair and Tachet des Combes, 2019).

A Track B method returns its policy and, for each nominal delta, the lower bound on
J(pi) - J(pi_b) that its published guarantee implies. For SPIBB, Theorem 2 of the paper states
that with probability 1 - delta,

    rho(pi_spibb, M) >= rho(pi_b, M) - zeta,
    zeta = 4 V_max / (1 - gamma) * sqrt( 2 / N_wedge * log( 2 |X| |A| 2^|X| / delta ) )
           - rho(pi_spibb, M_hat) + rho(pi_b, M_hat),

so the implied lower bound on the improvement is -zeta. Here rho is the infinite-horizon
discounted value from the start distribution (the paper's target) and V_max a known bound on the
absolute value of the return, R_max / (1 - gamma).

Two details differ between the paper and its public code, and both are parameters here:

* the set of bootstrapped pairs: the paper bootstraps pairs with N(s, a) < N_wedge, the code those
  with N(s, a) <= N_wedge (it keeps pairs with N > N_wedge). The default follows the paper;
* pairs never seen in the data: the code's model sends them nowhere (an all-zero row, so the
  episode ends with no further reward). The study's shared rule is a self-loop
  (:func:`offcal.benchmark.empirical_mdp`), which is the default; the code's rule is used only to
  reproduce the paper's gridworld (tests/test_trackb.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .benchmark import Problem
from .data import Trajectories, transition_counts


def mle_model(problem: Problem, counts: np.ndarray, unseen: str = "self_loop"
              ) -> tuple[np.ndarray, np.ndarray]:
    """(P_hat, R_hat) from counts. ``unseen`` is "self_loop" (the study's rule) or "terminal"
    (an all-zero row, as in the SPIBB code)."""
    counts = np.asarray(counts, dtype=np.float64)
    tot = counts.sum(axis=2, keepdims=True)
    P = np.divide(counts, tot, out=np.zeros_like(counts), where=tot > 0)
    if unseen == "self_loop":
        s, a = np.nonzero(tot[..., 0] == 0)
        P[s, a, s] = 1.0
    elif unseen != "terminal":
        raise ValueError("unseen must be 'self_loop' or 'terminal'")
    R = problem.pair_reward + (P @ problem.entry_reward if problem.entry_reward is not None else 0)
    return P, R


def discounted_values(P: np.ndarray, R: np.ndarray, pi: np.ndarray, gamma: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Infinite-horizon V and Q of pi by a linear solve; P may have all-zero (terminal) rows."""
    S = P.shape[0]
    P_pi = np.einsum("sat,sa->st", P, pi)
    v = np.linalg.solve(np.eye(S) - gamma * P_pi, (pi * R).sum(axis=1))
    return v, R + gamma * P @ v


def pi_b_spibb(P: np.ndarray, R: np.ndarray, pi_b: np.ndarray, valid: np.ndarray,
               counts_sa: np.ndarray, n_wedge: float, gamma: float, strict: bool = False,
               max_iter: int = 10_000) -> np.ndarray:
    """Pi_b-SPIBB policy iteration in the model (P, R) (the paper's Algorithm 1).

    In each state, actions that are bootstrapped keep their baseline probability; the baseline
    mass of the others goes to the one among them with the highest Q. Bootstrapped means
    N(s, a) < n_wedge (paper) or, with ``strict``, N(s, a) <= n_wedge (public code). Ties go to the
    first action, as in the code, and an action is replaced only by one whose Q is higher by
    more than rounding error. Returns the converged policy.
    """
    trusted = (counts_sa > n_wedge if strict else counts_sa >= n_wedge) & valid
    free_mass = np.where(trusted, pi_b, 0.0).sum(axis=1)
    base = np.where(trusted, 0.0, pi_b)
    pi = pi_b.copy()
    current = None
    for _ in range(max_iter):
        _, q = discounted_values(P, R, pi, gamma)
        qt = np.where(trusted, q, -np.inf)
        best = np.argmax(qt, axis=1)
        if current is not None:
            # keep the current action unless another is better by more than rounding error;
            # without this, two actions with equal Q can swap forever
            tol = 1e-10 * max(1.0, float(np.abs(q).max()))
            keep = qt[np.arange(len(best)), current] >= qt[np.arange(len(best)), best] - tol
            best = np.where(keep, current, best)
        current = best
        new = base.copy()
        rows = np.flatnonzero(trusted.any(axis=1))
        new[rows, best[rows]] += free_mass[rows]
        if np.array_equal(new, pi):
            return pi
        pi = new
    raise RuntimeError("Pi_b-SPIBB policy iteration did not converge")  # pragma: no cover


def spibb_zeta_term(problem: Problem, n_wedge: float, delta: np.ndarray) -> np.ndarray:
    """The data-independent part of zeta in Theorem 2."""
    v_max = max(abs(problem.reward_lo), abs(problem.reward_hi)) / (1.0 - problem.gamma)
    S, A = problem.n_states, problem.n_actions
    log = np.log(2.0 * S * A / np.asarray(delta)) + S * np.log(2.0)
    return 4.0 * v_max / (1.0 - problem.gamma) * np.sqrt(2.0 / n_wedge * log)


@dataclass(frozen=True)
class SPIBB:
    """Track B method 8: Pi_b-SPIBB with the lower bound -zeta of its Theorem 2."""

    n_wedge: float = 20.0
    strict: bool = False
    name: str = "spibb"

    def fit(self, problem: Problem, data: Trajectories, deltas: np.ndarray,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if problem.gamma >= 1.0:
            raise ValueError("SPIBB's guarantee needs gamma < 1")
        counts = transition_counts(data, problem.n_states, problem.n_actions)
        P, R = mle_model(problem, counts)
        pi = pi_b_spibb(P, R, problem.pi_b, problem.valid, counts.sum(axis=2), self.n_wedge,
                        problem.gamma, self.strict)
        v_pi = problem.rho0 @ discounted_values(P, R, pi, problem.gamma)[0]
        v_b = problem.rho0 @ discounted_values(P, R, problem.pi_b, problem.gamma)[0]
        return pi, v_pi - v_b - spibb_zeta_term(problem, self.n_wedge, deltas)
