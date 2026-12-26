"""The benchmark interface: what a certification method may see, the shared candidate rule, and
the protocol every method implements (roadmap step 7; preregistration §2 and §5).

A method never sees the true transition kernel. It gets a :class:`Problem` (everything about the
MDP that is treated as known) and the data, and returns one-sided lower bounds on
Delta = J(pi_c) - J(pi_b), one per nominal level delta. It certifies at level delta iff its bound
is above zero. Everything else (exact truth, false-improvement bookkeeping) lives in
:mod:`offcal.runner`, out of the methods' reach.

What is treated as known, and why:

* the state and action sets, which actions are valid, gamma, H and the start distribution;
* the behaviour policy pi_b everywhere (it is the logging policy, and HCPI-style methods assume
  it is known);
* the expected reward R(s, a). Model-based methods use it; importance-sampling methods use the
  logged rewards only. In the pilot families F1 and F3 the logged reward equals R(s, a), so the
  two agree wherever data exist. Whether model-based methods should estimate R instead is open
  and must be settled before the freeze (recorded in the pilot report);
* the range of a single trajectory's return, which concentration bounds need.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .data import Trajectories, transition_counts
from .mdp import FiniteMDP, TabularMDP, check_policy, discount_mass


@dataclass(frozen=True, eq=False)
class Problem:
    """The known part of a cell: an MDP without its transition kernel, plus pi_b."""

    n_states: int
    n_actions: int
    R: np.ndarray
    rho0: np.ndarray
    gamma: float
    horizon: int
    valid: np.ndarray
    pi_b: np.ndarray
    return_lo: float  # smallest possible return of one trajectory
    return_hi: float  # largest possible return of one trajectory

    @property
    def return_width(self) -> float:
        return self.return_hi - self.return_lo


def realised_reward_range(mdp: TabularMDP) -> tuple[float, float]:
    """Smallest and largest reward that can be logged on one step, over every valid (s, a) and
    every next state reachable from it (realised rewards, see offcal.mdp.validate_entry_reward)."""
    u = getattr(mdp, "entry_reward", None)
    R = np.asarray(mdp.R)
    if u is None:
        r = R[mdp.valid]
        return float(r.min()), float(r.max())
    eu = mdp.expect(u)
    lo, hi = np.inf, -np.inf
    for s, a in zip(*np.nonzero(mdp.valid), strict=True):
        if hasattr(mdp, "row"):  # SparseMDP: (successor indices, probabilities)
            idx, p = mdp.row(s, a)
            succ = idx[p > 0]
        else:
            succ = np.flatnonzero(mdp.P[s, a])  # type: ignore[attr-defined]
        vals = R[s, a] - eu[s, a] + u[succ]
        lo, hi = min(lo, float(vals.min())), max(hi, float(vals.max()))
    return lo, hi


def make_problem(mdp: TabularMDP, pi_b: np.ndarray) -> Problem:
    """The known part of ``mdp`` for behaviour policy ``pi_b``."""
    pi_b = check_policy(mdp, pi_b)
    r_lo, r_hi = realised_reward_range(mdp)
    mass = discount_mass(mdp.gamma, mdp.horizon)
    return Problem(mdp.n_states, mdp.n_actions, np.asarray(mdp.R), np.asarray(mdp.rho0),
                   mdp.gamma, mdp.horizon, np.asarray(mdp.valid), pi_b,
                   r_lo * mass, r_hi * mass)


def empirical_mdp(problem: Problem, counts: np.ndarray) -> FiniteMDP:
    """Maximum-likelihood MDP from transition counts, with the known R, rho0, gamma and H.

    A valid (s, a) pair with no observed transition has no maximum-likelihood kernel; it is
    given a self-loop. (Any fixed choice is arbitrary; the self-loop keeps the model inside the
    support of the data and is recorded here so that every model-based method uses the same one.)
    """
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=2, keepdims=True)
    P = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    unseen = totals[..., 0] == 0
    s_idx, a_idx = np.nonzero(unseen)
    P[s_idx, a_idx, s_idx] = 1.0
    return FiniteMDP(P, problem.R, problem.rho0, problem.gamma, problem.horizon, problem.valid)


def candidate_policy(problem: Problem, data: Trajectories, tol: float = 1e-12) -> np.ndarray:
    """The shared Track A candidate (preregistration §5).

    The optimal stationary policy of the maximum-likelihood MDP estimated from ``data``. A valid
    (s, a) pair that was never tried gets the value R_min / (1 - gamma), with R_min the smallest
    expected reward over valid pairs, so it is chosen only where no tried action exists; ties are
    split uniformly. Needs gamma < 1.
    """
    if problem.gamma >= 1.0:
        raise ValueError("the candidate rule needs gamma < 1")
    counts = transition_counts(data, problem.n_states, problem.n_actions).astype(np.float64)
    tried = counts.sum(axis=2) > 0
    totals = counts.sum(axis=2, keepdims=True)
    P = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    floor = float(problem.R[problem.valid].min()) / (1.0 - problem.gamma)
    stop = tol * (1.0 - problem.gamma) / (2.0 * problem.gamma)
    v = np.zeros(problem.n_states)
    for _ in range(1_000_000):
        q = np.where(tried, problem.R + problem.gamma * (P @ v), floor)
        v_new = np.where(problem.valid, q, -np.inf).max(axis=1)
        if np.max(np.abs(v_new - v)) < stop:
            break
        v = v_new
    else:  # pragma: no cover - value iteration on a contraction always converges
        raise RuntimeError("value iteration did not converge")
    q = np.where(problem.valid, np.where(tried, problem.R + problem.gamma * (P @ v_new), floor),
                 -np.inf)
    best = q.max(axis=1, keepdims=True)
    ties = (q >= best - 1e-9 * np.maximum(1.0, np.abs(best))) & problem.valid
    return ties / ties.sum(axis=1, keepdims=True)


class Certifier(Protocol):
    """A Track A certification method.

    ``lower_bounds`` returns one lower bound on J(pi_c) - J(pi_b) for each delta in ``deltas``.
    ``cert`` is the certification split and ``data`` the whole dataset (the posterior method uses
    all of it, preregistration §5 method 6); everything random must come from ``rng``.
    """

    name: str

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray: ...
