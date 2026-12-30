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
* the reward function, as the reward of a transition: r(s, a, s') = c(s, a) + u(s'), with c a
  per-pair reward (a step cost, a pumping cost) and u an optional reward for entering s' (a goal,
  a trap, the end of a game). Model-based methods use it to compute expected rewards under their
  own kernels; importance-sampling methods use the logged rewards only. The expected reward R(s, a)
  of the true MDP is not given: R(s, a) = c(s, a) + sum_s' P(s' | s, a) u(s') carries information
  about P, so handing it to a method would leak the true dynamics;
* the range of one step's reward and so of one trajectory's return, which concentration bounds
  need (an a-priori bound, the usual assumption of these methods);
* for the linear family L1 only, the feature map phi(s, a) (not the next-state factors or the
  reward weights), which function-approximation methods use.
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
    pair_reward: np.ndarray  # c(s, a), shape (S, A)
    entry_reward: np.ndarray | None  # u(s'), shape (S,), or None
    rho0: np.ndarray
    gamma: float
    horizon: int
    valid: np.ndarray
    pi_b: np.ndarray
    return_lo: float  # smallest possible return of one trajectory
    return_hi: float  # largest possible return of one trajectory

    reward_lo: float  # smallest possible one-step reward
    reward_hi: float  # largest possible one-step reward
    # feature map phi(s, a), shape (S, A, d), for families that give one (L1); None otherwise
    features: np.ndarray | None = None
    # next states the rules allow from each (s, a), CSR (S * A, S) of bools, for a family whose
    # posterior prior is restricted to them (G1, preregistration §5 method 6); None: all states
    support: object | None = None

    @property
    def return_width(self) -> float:
        return self.return_hi - self.return_lo

    def expected_reward(self, kernels: np.ndarray) -> np.ndarray:
        """c(s, a) + sum_s' K(s' | s, a) u(s') for a kernel of shape (..., S, A, S)."""
        if self.entry_reward is None:
            return np.broadcast_to(self.pair_reward, kernels.shape[:-1])
        return self.pair_reward + kernels @ self.entry_reward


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


def make_problem(mdp: TabularMDP, pi_b: np.ndarray, known_support: bool = False) -> Problem:
    """The known part of ``mdp`` for behaviour policy ``pi_b``. With ``known_support`` the
    problem also carries the support of each P(. | s, a), for the posterior's prior (G1)."""
    pi_b = check_policy(mdp, pi_b)
    r_lo, r_hi = realised_reward_range(mdp)
    mass = discount_mass(mdp.gamma, mdp.horizon)
    u = getattr(mdp, "entry_reward", None)
    # c = R - E_P[u]: every family builds R this way, so c itself does not depend on P
    c = np.asarray(mdp.R) if u is None else np.asarray(mdp.R) - mdp.expect(u)
    support = None
    if known_support:
        import scipy.sparse as sp

        T = getattr(mdp, "T", None)
        if T is None:
            T = sp.csr_matrix(np.asarray(mdp.P).reshape(  # type: ignore[attr-defined]
                mdp.n_states * mdp.n_actions, mdp.n_states))
        support = sp.csr_matrix(T > 0)
    return Problem(mdp.n_states, mdp.n_actions, c, None if u is None else np.asarray(u),
                   np.asarray(mdp.rho0), mdp.gamma, mdp.horizon, np.asarray(mdp.valid), pi_b,
                   r_lo * mass, r_hi * mass, r_lo, r_hi, getattr(mdp, "features", None),
                   support)


def empirical_mdp(problem: Problem, counts) -> TabularMDP:
    """Maximum-likelihood MDP from transition counts, with the known reward function, rho0,
    gamma and H; its expected reward is c + P_hat u.

    A valid (s, a) pair with no observed transition has no maximum-likelihood kernel; it is
    given a self-loop. (Any fixed choice is arbitrary; the self-loop keeps the model inside the
    support of the data and is recorded here so that every model-based method uses the same one.)

    Above `offcal.sparsemodels.DENSE_MAX_STATES` states, or when ``counts`` is sparse, the model
    is returned as a :class:`offcal.sparse.SparseMDP` with the same probabilities.
    """
    from . import sparsemodels

    if sparsemodels.use_sparse(problem.n_states) or hasattr(counts, "tocsr"):
        from .sparse import SparseMDP

        if not hasattr(counts, "tocsr"):
            import scipy.sparse as sp

            counts = sp.csr_matrix(np.asarray(counts, dtype=np.float64).reshape(
                problem.n_states * problem.n_actions, problem.n_states))
        T = sparsemodels.mle_matrix(counts)
        return SparseMDP(T, sparsemodels.model_expected_reward(problem, T), problem.rho0,
                         problem.gamma, problem.horizon, problem.valid)
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=2, keepdims=True)
    P = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    unseen = totals[..., 0] == 0
    s_idx, a_idx = np.nonzero(unseen)
    P[s_idx, a_idx, s_idx] = 1.0
    return FiniteMDP(P, problem.expected_reward(P), problem.rho0, problem.gamma, problem.horizon,
                     problem.valid)


def candidate_policy(problem: Problem, data: Trajectories, tol: float = 1e-12) -> np.ndarray:
    """The shared Track A candidate (preregistration §5).

    The optimal stationary policy of the maximum-likelihood MDP estimated from ``data``. A valid
    (s, a) pair that was never tried gets the value r_min / (1 - gamma), with r_min the smallest
    possible one-step reward, and is chosen only where no valid action of its state was tried
    (`_eligible`); ties are split uniformly. With gamma = 1 (G1, whose games end within H moves)
    the optimal values are those with H steps to go, found by H steps of backward induction, and
    an untried pair gets H r_min, at most any H-step return of a tried action.

    Above `offcal.sparsemodels.DENSE_MAX_STATES` states the same computation runs on a sparse
    maximum-likelihood kernel.
    """
    from . import sparsemodels

    if sparsemodels.use_sparse(problem.n_states):
        S, A = problem.n_states, problem.n_actions
        counts_sp = sparsemodels.sparse_counts(data, S, A)
        tot = np.asarray(counts_sp.sum(axis=1)).ravel()
        tried = (tot > 0).reshape(S, A)
        scale = np.divide(1.0, tot, out=np.zeros_like(tot), where=tot > 0)
        Psp = sparsemodels.sp.diags(scale) @ counts_sp  # unseen rows empty, as below
        R_hat = sparsemodels.model_expected_reward(problem, Psp)

        def P_at(v: np.ndarray) -> np.ndarray:
            return (Psp @ v).reshape(S, A)
    else:
        counts = transition_counts(data, problem.n_states, problem.n_actions).astype(np.float64)
        tried = counts.sum(axis=2) > 0
        totals = counts.sum(axis=2, keepdims=True)
        P = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        R_hat = problem.expected_reward(P)

        def P_at(v: np.ndarray) -> np.ndarray:
            return P @ v
    v = np.zeros(problem.n_states)
    if problem.gamma >= 1.0:
        floor = problem.horizon * problem.reward_lo
        for _ in range(problem.horizon):
            q = np.where(tried, R_hat + P_at(v), floor)
            v = np.where(problem.valid, q, -np.inf).max(axis=1)
        return _greedy(problem, q, _eligible(problem, tried))  # q: values with H steps to go
    floor = problem.reward_lo / (1.0 - problem.gamma)
    stop = tol * (1.0 - problem.gamma) / (2.0 * problem.gamma)
    for _ in range(1_000_000):
        q = np.where(tried, R_hat + problem.gamma * P_at(v), floor)
        v_new = np.where(problem.valid, q, -np.inf).max(axis=1)
        if np.max(np.abs(v_new - v)) < stop:
            break
        v = v_new
    else:  # pragma: no cover - value iteration on a contraction always converges
        raise RuntimeError("value iteration did not converge")
    q = np.where(tried, R_hat + problem.gamma * P_at(v_new), floor)
    return _greedy(problem, q, _eligible(problem, tried))


def _eligible(problem: Problem, tried: np.ndarray) -> np.ndarray:
    """The actions the candidate may choose: the tried valid ones in a state where any valid
    action was tried, and every valid action in a state where none was. An untried pair's value
    is the smallest possible return, so it can only tie with a tried action, never beat one; this
    keeps such a tie from putting weight on an action the data never logged."""
    tried_valid = tried & problem.valid
    return np.where(tried_valid.any(axis=1, keepdims=True), tried_valid, problem.valid)


def _greedy(problem: Problem, q: np.ndarray, eligible: np.ndarray | None = None) -> np.ndarray:
    """Uniform over the eligible actions (by default the valid ones) within 1e-9 (relative) of
    the best eligible value."""
    allowed = problem.valid if eligible is None else eligible
    q = np.where(allowed, q, -np.inf)
    best = q.max(axis=1, keepdims=True)
    ties = (q >= best - 1e-9 * np.maximum(1.0, np.abs(best))) & allowed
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
