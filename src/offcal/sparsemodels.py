"""Model-based computations for MDPs with many states, without dense (S, A, S) arrays.

The model-based methods hold kernels as dense arrays: one maximum-likelihood model for the shared
candidate, method 10 and method 11, and a batch of B = 2,000 (or M = 1,999) for methods 5 to 7.
At |S| = 251 (G7) the batch takes 3 GB; at |S| = 3,381 (G1) one kernel takes 0.8 GB and the
batch cannot be stored. This module computes the same quantities from the transitions that occur.

A batch of kernels is held as columns, one per (pair, next state) that can carry probability,
with pair = s * A + a, and a matrix of values of shape (B, number of columns). A
maximum-likelihood kernel puts probability only on observed transitions and, for a pair with no
observed transition, on the self-loop (`offcal.benchmark.empirical_mdp`), so the columns of a
bootstrap batch are the transitions observed in the certification split plus one self-loop
column per pair. Every value is then the dense code's value to floating-point rounding: the
random draws are the same, only the order of summation changes (`tests/test_sparsemodels.py`).

The posterior (method 6) is the exception: its prior puts mass on every next state, so its
kernels are dense by definition. For families up to a few hundred states the dense posterior is
drawn in chunks of samples (`posterior_values_dense_chunked`), the same draws in the same order.
For G1 the dense prior would need 2 x 10^11 gamma draws per dataset, and the preregistration
(§5, method 6) restricts its prior to the next states that the rules of the game allow; with that
support given, `posterior_batch_known_support` draws only on it.

The dense code is used up to DENSE_MAX_STATES states, which covers every development family and
G2 to G6, so their results are unchanged; this module is used above it (G1 and G7).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:  # pragma: no cover
    from .benchmark import Problem
    from .data import Trajectories

DENSE_MAX_STATES = 100
CHUNK = 250  # kernels evaluated at once; bounds memory, does not change any value


def use_sparse(n_states: int) -> bool:
    """Whether the model-based methods use this module for an MDP with ``n_states`` states."""
    return n_states > DENSE_MAX_STATES


def _flat_transitions(traj: Trajectories, S: int, A: int) -> np.ndarray:
    """Index (s * A + a) * S + s' of every observed transition, shape (n, H)."""
    pair = traj.states[:, :-1].astype(np.int64) * A + traj.actions
    return pair * S + traj.states[:, 1:]


def sparse_counts(traj: Trajectories, S: int, A: int) -> sp.csr_matrix:
    """N as a CSR matrix of shape (S * A, S): row s * A + a holds N[s, a, :]."""
    flat = _flat_transitions(traj, S, A).ravel()
    keys, counts = np.unique(flat, return_counts=True)
    return sp.csr_matrix((counts.astype(np.float64), (keys // S, keys % S)), shape=(S * A, S))


def mle_matrix(counts: sp.csr_matrix) -> sp.csr_matrix:
    """Maximum-likelihood kernel as a CSR matrix (S * A, S), with a self-loop for every pair that
    has no observed transition (the rule of `offcal.benchmark.empirical_mdp`)."""
    SA, S = counts.shape
    A = SA // S
    tot = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(1.0, tot, out=np.zeros_like(tot), where=tot > 0)
    P = sp.diags(scale) @ counts
    unseen = np.flatnonzero(tot == 0)
    loops = sp.csr_matrix((np.ones(unseen.size), (unseen, unseen // A)), shape=(SA, S))
    return sp.csr_matrix(P + loops)


# ---- batches of kernels as columns ----


@dataclass(frozen=True)
class Columns:
    """The (pair, next state) columns of a batch of kernels."""

    n_states: int
    n_actions: int
    pair: np.ndarray  # (m,)
    nxt: np.ndarray  # (m,)

    @property
    def state(self) -> np.ndarray:
        return self.pair // self.n_actions

    @property
    def action(self) -> np.ndarray:
        return self.pair % self.n_actions

    def to_state(self) -> sp.csr_matrix:
        """(m, S) indicator of each column's source state, for summing columns into states."""
        m = self.pair.size
        return sp.csr_matrix((np.ones(m), (np.arange(m), self.state)), shape=(m, self.n_states))

    def to_pair(self) -> sp.csr_matrix:
        """(m, S * A) indicator of each column's pair."""
        m = self.pair.size
        SA = self.n_states * self.n_actions
        return sp.csr_matrix((np.ones(m), (np.arange(m), self.pair)), shape=(m, SA))


def values_from_chunks(cols: Columns, chunks: Iterator[np.ndarray], problem: Problem,
                       pis: list[np.ndarray], shared_target: bool = False) -> np.ndarray:
    """J of each policy under each kernel, shape (len(pis), B), from kernel values given chunk by
    chunk (each of shape (b, m), rows summing to 1 within each pair). The same H-step backward
    induction as `offcal.certifiers.batched_values`. With ``shared_target`` the whole batch must
    come as one chunk, since every member backs up the batch mean."""
    # per policy, the columns it can reach (pi(a | s) > 0), grouped by source state so that a
    # sum over a state's columns is one reduceat; dropped columns would only add zeros
    order = np.argsort(cols.state, kind="stable")
    S = cols.n_states
    u = problem.entry_reward
    plans = []
    for pi in pis:
        idx = order[pi[cols.state[order], cols.action[order]] > 0]
        st = cols.state[idx]
        starts = np.flatnonzero(np.r_[True, st[1:] != st[:-1]]) if idx.size else idx
        plans.append((idx, pi[cols.state[idx], cols.action[idx]], cols.nxt[idx], starts,
                      st[starts] if idx.size else idx))

    def by_state(X: np.ndarray, starts: np.ndarray, present: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], S))
        if starts.size:
            out[:, present] = np.add.reduceat(X, starts, axis=1)
        return out

    out: list[list[np.ndarray]] = [[] for _ in pis]
    n_chunks = 0
    for vals in chunks:
        n_chunks += 1
        if shared_target and n_chunks > 1:
            raise ValueError("a shared-target batch must be evaluated as one chunk")
        for i, pi in enumerate(pis):
            idx, weight, nxt, starts, present = plans[i]
            W = vals[:, idx] * weight  # (b, m_i): pi(a|s) K(s'|s,a)
            r_pi = (pi * problem.pair_reward).sum(axis=1)[None, :]
            if u is not None:
                r_pi = r_pi + by_state(W * u[nxt], starts, present)
            v = np.zeros((vals.shape[0], S))
            for _ in range(problem.horizon):
                target = np.broadcast_to(v.mean(axis=0), v.shape) if shared_target else v
                v = r_pi + problem.gamma * by_state(W * target[:, nxt], starts, present)
            out[i].append(v @ problem.rho0)
    return np.array([np.concatenate(o) for o in out])


@dataclass(frozen=True)
class BootstrapBatch:
    """Maximum-likelihood kernels of n resamples of a set of trajectories, held as the
    resampling weights and the observed transitions; values are formed chunk by chunk."""

    cols: Columns  # observed transitions, then one self-loop column per pair
    n_observed: int
    per_traj: sp.csr_matrix  # (n trajectories, n_observed) transition counts
    weights: np.ndarray  # (B, n trajectories)

    @property
    def size(self) -> int:
        return self.weights.shape[0]

    def chunks(self, size: int = CHUNK) -> Iterator[np.ndarray]:
        to_pair = self.cols.to_pair()[: self.n_observed]
        SA = self.cols.n_states * self.cols.n_actions
        for lo in range(0, self.size, size):
            w = self.weights[lo:lo + size]
            counts = np.asarray((self.per_traj.T @ w.T).T)  # (b, n_observed)
            tot = np.asarray(counts @ to_pair) if self.n_observed else np.zeros((len(w), SA))
            obs = np.divide(counts, tot[:, self.cols.pair[: self.n_observed]],
                            out=np.zeros_like(counts),
                            where=tot[:, self.cols.pair[: self.n_observed]] > 0)
            yield np.concatenate([obs, (tot == 0).astype(np.float64)], axis=1)


def resampled_batch(cert: Trajectories, problem: Problem, n: int,
                    rng: np.random.Generator) -> BootstrapBatch:
    """The kernels of `offcal.certifiers._resampled_kernels`, from the same multinomial draw."""
    S, A = problem.n_states, problem.n_actions
    weights = rng.multinomial(cert.n, np.full(cert.n, 1.0 / cert.n), size=n).astype(np.float64)
    flat = _flat_transitions(cert, S, A).ravel()
    keys, inv = np.unique(flat, return_inverse=True)
    rows = np.repeat(np.arange(cert.n), cert.horizon)
    per_traj = sp.csr_matrix((np.ones(flat.size), (rows, inv.ravel())),
                             shape=(cert.n, keys.size))
    pairs = np.arange(S * A)
    cols = Columns(S, A, np.concatenate([keys // S, pairs]),
                   np.concatenate([keys % S, pairs // A]))
    return BootstrapBatch(cols, keys.size, per_traj, weights)


def bootstrap_values(batch: BootstrapBatch, problem: Problem, pis: list[np.ndarray],
                     shared_target: bool = False) -> np.ndarray:
    size = batch.size if shared_target else CHUNK
    return values_from_chunks(batch.cols, batch.chunks(size), problem, pis, shared_target)


# ---- the posterior ----


def posterior_values_dense_chunked(counts: np.ndarray, alpha0: float, n_samples: int,
                                   problem: Problem, pis: list[np.ndarray],
                                   rng: np.random.Generator, size: int = 100) -> np.ndarray:
    """Posterior Dirichlet(alpha0 + N) kernels over every next state, drawn and evaluated in
    chunks of ``size`` samples: the same gamma draws, in the same order, as one call of
    `offcal.posterior.sample_posterior_kernels`."""
    from .certifiers import batched_values

    alpha = alpha0 + np.asarray(counts, dtype=np.float64)
    out = []
    for lo in range(0, n_samples, size):
        b = min(size, n_samples - lo)
        g = rng.standard_gamma(alpha, size=(b, *alpha.shape))
        out.append(batched_values(g / g.sum(axis=-1, keepdims=True), problem, pis))
    return np.concatenate(out, axis=1)


def posterior_values_known_support(counts: sp.csr_matrix, support: sp.csr_matrix,
                                   alpha0: float, n_samples: int, problem: Problem,
                                   pis: list[np.ndarray], rng: np.random.Generator,
                                   size: int = CHUNK) -> np.ndarray:
    """Posterior Dirichlet(alpha0 + N) on each pair's known support: the next states that
    ``support`` (CSR, (S * A, S)) marks as possible. Drawn row by row as normalised gammas, in the
    order of the support's entries, so that with a full support the draws equal those of the
    dense posterior."""
    S, A = problem.n_states, problem.n_actions
    sup = sp.csr_matrix(support, dtype=bool)
    sup.sort_indices()
    pair = np.repeat(np.arange(S * A), np.diff(sup.indptr))
    nxt = sup.indices.astype(np.int64)
    n_at = np.asarray(sp.csr_matrix(counts)[pair, nxt]).ravel()
    if not np.isclose(n_at.sum(), counts.sum()):
        raise ValueError("observed transitions fall outside the known support")
    alpha = alpha0 + n_at
    cols = Columns(S, A, pair, nxt)
    to_pair = cols.to_pair()

    def chunks() -> Iterator[np.ndarray]:
        for lo in range(0, n_samples, size):
            b = min(size, n_samples - lo)
            g = rng.standard_gamma(alpha, size=(b, alpha.size))
            tot = np.asarray(g @ to_pair)
            yield g / tot[:, pair]

    return values_from_chunks(cols, chunks(), problem, pis)


# ---- one model: candidate rule, robust bound ----


def model_expected_reward(problem: Problem, P: sp.csr_matrix) -> np.ndarray:
    """c(s, a) + sum_s' P(s' | s, a) u(s'), shape (S, A)."""
    if problem.entry_reward is None:
        return np.asarray(problem.pair_reward)
    S, A = problem.n_states, problem.n_actions
    return problem.pair_reward + (P @ problem.entry_reward).reshape(S, A)


def l1_worst_expectation_sparse(P: sp.csr_matrix, radius: np.ndarray,
                                w: np.ndarray) -> np.ndarray:
    """`offcal.certifiers.l1_worst_expectation` for every row of a CSR kernel (S * A, S):
    min p . w over the L1 ball of ``radius`` (one per row) around the row, within the simplex.
    Up to radius / 2 of mass moves to the state with the smallest w, taken from the row's
    states in decreasing order of w; states outside the row's support carry no mass, so only
    its entries are visited. Shape (S * A,)."""
    P = sp.csr_matrix(P)
    SA = P.shape[0]
    k = int(np.argmin(w))
    row = np.repeat(np.arange(SA), np.diff(P.indptr))
    nxt, p = P.indices, P.data
    base = np.bincount(row, weights=p * w[nxt], minlength=SA)
    p_k = np.bincount(row[nxt == k], weights=p[nxt == k], minlength=SA)
    eps = np.minimum(np.ravel(radius) / 2.0, 1.0 - p_k)
    keep = nxt != k
    r, q, wq = row[keep], p[keep], w[nxt[keep]]
    order = np.lexsort((-wq, r))
    r, q, wq = r[order], q[order], wq[order]
    cum = np.cumsum(q)
    starts = np.searchsorted(r, np.arange(SA))
    before_row = np.concatenate([[0.0], cum])[starts]  # mass of earlier rows
    above = cum - q - before_row[r]  # mass of the same row's states with larger w
    take = np.clip(eps[r] - above, 0.0, q)
    return base + eps * w[k] - np.bincount(r, weights=take * wq, minlength=SA)


def robust_value_sparse(problem: Problem, P: sp.csr_matrix, radius: np.ndarray,
                        pi: np.ndarray, pessimistic: bool) -> float:
    """`offcal.certifiers.RobustModelBound._robust_value` on a CSR kernel."""
    S, A = problem.n_states, problem.n_actions
    u = problem.entry_reward if problem.entry_reward is not None else np.zeros(S)
    v = np.zeros(S)
    sign = 1.0 if pessimistic else -1.0
    for _ in range(problem.horizon):
        w = u + problem.gamma * v
        q = problem.pair_reward + sign * l1_worst_expectation_sparse(
            P, radius, sign * w).reshape(S, A)
        v = (pi * q).sum(axis=1)
    return float(problem.rho0 @ v)


def robust_greedy_q_sparse(problem: Problem, P: sp.csr_matrix, radius: np.ndarray) -> np.ndarray:
    """Robust optimal Q with H steps to go (`offcal.constructive.robust_greedy_policy`)."""
    S, A = problem.n_states, problem.n_actions
    u = problem.entry_reward if problem.entry_reward is not None else np.zeros(S)
    v = np.zeros(S)
    q = problem.pair_reward
    for _ in range(problem.horizon):
        q = problem.pair_reward + l1_worst_expectation_sparse(
            P, radius, u + problem.gamma * v).reshape(S, A)
        v = np.where(problem.valid, q, -np.inf).max(axis=1)
    return q
