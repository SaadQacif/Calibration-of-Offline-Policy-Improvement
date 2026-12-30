"""Dirichlet posterior over transition kernels and the order-statistic lower bound.

This is the machinery behind preregistration method 6 and Propositions 1 and 2 of
``docs/derivations.md``. Rewards, the initial distribution, gamma and H are treated as known;
only the transition kernel is uncertain.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .mdp import FiniteMDP, check_policy


def sample_posterior_kernels(counts: np.ndarray, alpha0: float, n_samples: int,
                             rng: np.random.Generator) -> np.ndarray:
    """Draw kernels from the posterior Dirichlet(alpha0 + N[s, a, :]) of every (s, a) row.

    ``counts`` has shape (S, A, S); the result has shape (n_samples, S, A, S). Rows are drawn
    independently, as the prior is a product of Dirichlets.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 3 or counts.shape[0] != counts.shape[2] or np.any(counts < 0):
        raise ValueError("counts must be a non-negative array of shape (S, A, S)")
    if alpha0 <= 0:
        raise ValueError("alpha0 must be positive")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    # Dirichlet via normalised gammas, vectorised over all rows and samples
    g = rng.standard_gamma(alpha0 + counts, size=(n_samples, *counts.shape))
    return g / g.sum(axis=-1, keepdims=True)


def batched_policy_values(kernels: np.ndarray, mdp: FiniteMDP, pi: np.ndarray) -> np.ndarray:
    """J(pi) under each kernel in ``kernels`` (shape (M, S, A, S)), all other parts from ``mdp``.

    Same backward induction as :func:`offcal.exact.policy_value`, vectorised over kernels.
    """
    pi = check_policy(mdp, pi)
    kernels = np.asarray(kernels, dtype=np.float64)
    if kernels.shape[1:] != mdp.P.shape:
        raise ValueError(f"kernels must have shape (M, {', '.join(map(str, mdp.P.shape))})")
    P_pi = np.einsum("sa,msat->mst", pi, kernels)
    r_pi = np.einsum("sa,sa->s", pi, mdp.R)
    v = np.zeros((kernels.shape[0], mdp.n_states))
    for _ in range(mdp.horizon):
        v = r_pi[None] + mdp.gamma * np.einsum("mst,mt->ms", P_pi, v)
    return v @ mdp.rho0


def order_statistic_index(delta: float, n_samples: int) -> int:
    """k = floor(delta * (M + 1)), the rank used by the finite-sample bound (Proposition 2).

    The nominal level is the decimal number that ``delta`` is written as (its shortest
    representation, so 0.05 means 1/20 and not the binary float nearest to it), and k is computed
    from it in exact rational arithmetic. So delta = 0.05 and M = 1999 give exactly 100, a level
    just below a multiple of 1 / (M + 1) gives the rank below, and 0 <= k <= M for every delta in
    (0, 1).
    """
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    k = math.floor(Fraction(repr(float(delta))) * (n_samples + 1))
    if not 0 <= k <= n_samples:  # cannot happen for 0 < delta < 1; kept as a guard
        raise AssertionError(f"rank {k} outside 0..{n_samples}")
    return k


def order_statistic_lower_bound(samples: np.ndarray, delta: float) -> float:
    """Lower bound L = k-th smallest sample with k = floor(delta (M + 1)); -inf if k = 0.

    Under the matched prior, Pr(true value < L) <= k / (M + 1) <= delta exactly, for any M
    (``docs/derivations.md``, Lemma 1 and Proposition 2).
    """
    samples = np.asarray(samples, dtype=np.float64).ravel()
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("samples must be a non-empty array of finite values")
    k = order_statistic_index(delta, samples.size)
    if k == 0:
        return float("-inf")
    return float(np.partition(samples, k - 1)[k - 1])
