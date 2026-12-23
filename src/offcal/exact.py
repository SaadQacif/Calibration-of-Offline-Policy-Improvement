"""Exact policy evaluation, occupancies and optimal values.

Every function accepts a dense :class:`offcal.mdp.FiniteMDP` or a sparse
:class:`offcal.sparse.SparseMDP` (anything implementing :class:`offcal.mdp.TabularMDP`).

Nothing in this module samples. These functions are the study's ground truth, so each one is
tested against an independent computation (closed form, brute force over deterministic
policies, or Monte Carlo) in ``tests/test_exact.py``.

Conventions
-----------
``values[k, s]`` is the expected discounted return collected in the next ``k`` steps from state
``s``, so ``values[0] = 0`` and ``values[H]`` is the full-horizon value. The study's target is

    J(pi) = rho0 @ values[H]  =  E[ sum_{t<H} gamma^t r_t ].
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mdp import ATOL, FiniteMDP, TabularMDP, check_policy


def policy_matrices(mdp: TabularMDP, pi: np.ndarray):
    """State-to-state transition matrix and expected one-step reward under ``pi``.

    The matrix is a dense array for a dense MDP and a CSR matrix for a sparse one.
    """
    pi = check_policy(mdp, pi)
    r_pi = np.einsum("sa,sa->s", pi, mdp.R)
    if isinstance(mdp, FiniteMDP):
        return np.einsum("sa,sat->st", pi, mdp.P), r_pi
    S, A = mdp.n_states, mdp.n_actions
    Pi = sp.csr_matrix((pi.ravel(), (np.repeat(np.arange(S), A), np.arange(S * A))),
                       shape=(S, S * A))
    return sp.csr_matrix(Pi @ mdp.T), r_pi  # type: ignore[attr-defined]


def finite_horizon_values(mdp: TabularMDP, pi: np.ndarray) -> np.ndarray:
    """``values[k, s]`` for k = 0..H by backward induction (shape (H + 1, S))."""
    P_pi, r_pi = policy_matrices(mdp, pi)
    values = np.zeros((mdp.horizon + 1, mdp.n_states))
    for k in range(1, mdp.horizon + 1):
        values[k] = r_pi + mdp.gamma * P_pi @ values[k - 1]
    return values


def finite_horizon_q(mdp: TabularMDP, pi: np.ndarray) -> np.ndarray:
    """``q[k, s, a]``: take ``a`` now, then follow ``pi``, for k = 1..H steps in total.

    Shape (H + 1, S, A); ``q[0]`` is zero.
    """
    values = finite_horizon_values(mdp, pi)
    q = np.zeros((mdp.horizon + 1, mdp.n_states, mdp.n_actions))
    q[1:] = mdp.R[None] + mdp.gamma * np.moveaxis(mdp.expect(values[:-1].T), 2, 0)
    return q


def policy_value(mdp: TabularMDP, pi: np.ndarray) -> float:
    """J(pi) = E[sum_{t<H} gamma^t r_t] from s0 ~ rho0. This is the study's ground truth."""
    return float(mdp.rho0 @ finite_horizon_values(mdp, pi)[-1])


def infinite_horizon_values(mdp: TabularMDP, pi: np.ndarray) -> np.ndarray:
    """Discounted infinite-horizon values, solving (I - gamma P_pi) V = r_pi. Needs gamma < 1.

    Not the study's target; used to check the finite-horizon code (the two differ by at most
    gamma^H * max|r| / (1 - gamma)) and to build stationary candidate policies.

    Conditioning: P_pi is row-stochastic, so ||(I - gamma P_pi)^-1||_inf <= 1 / (1 - gamma) and
    the infinity-norm condition number is at most (1 + gamma) / (1 - gamma) (about 2,000 at
    gamma = 0.999). The solve therefore loses at most about log10 of that many digits.
    """
    if mdp.gamma >= 1.0:
        raise ValueError("infinite-horizon values need gamma < 1")
    P_pi, r_pi = policy_matrices(mdp, pi)
    if sp.issparse(P_pi):
        system = sp.identity(mdp.n_states, format="csc") - mdp.gamma * sp.csc_matrix(P_pi)
        return np.asarray(spla.spsolve(system, r_pi), dtype=np.float64)
    return np.linalg.solve(np.eye(mdp.n_states) - mdp.gamma * P_pi, r_pi)


def state_distributions(mdp: TabularMDP, pi: np.ndarray) -> np.ndarray:
    """``dist[t, s] = Pr(s_t = s)`` for t = 0..H-1 (shape (H, S))."""
    P_pi, _ = policy_matrices(mdp, pi)
    dist = np.zeros((mdp.horizon, mdp.n_states))
    dist[0] = mdp.rho0
    for t in range(1, mdp.horizon):
        dist[t] = P_pi.T @ dist[t - 1]
    return dist


def occupancy(mdp: TabularMDP, pi: np.ndarray) -> np.ndarray:
    """Normalised discounted state-action occupancy over the horizon, shape (S, A).

    d(s, a) = sum_{t<H} gamma^t Pr(s_t = s, a_t = a) / sum_{t<H} gamma^t, so d sums to 1 and
    J(pi) = discount_mass * sum_{s,a} d(s, a) R(s, a).
    """
    pi = check_policy(mdp, pi)
    dist = state_distributions(mdp, pi)
    weights = mdp.gamma ** np.arange(mdp.horizon)
    d_s = weights @ dist
    return d_s[:, None] * pi / mdp.discount_mass


def optimal_finite_horizon(mdp: TabularMDP, maximize: bool = True) -> np.ndarray:
    """Best (or worst) achievable ``values[k, s]`` over all policies, by backward induction.

    The optimum over the H-step horizon is attained by a deterministic *non-stationary* policy,
    so this is an upper (lower) bound on the value of every stationary policy. The study uses it
    to define the value range J*_max - J*_min.
    """
    pick = np.max if maximize else np.min
    fill = -np.inf if maximize else np.inf
    values = np.zeros((mdp.horizon + 1, mdp.n_states))
    for k in range(1, mdp.horizon + 1):
        q = mdp.R + mdp.gamma * mdp.expect(values[k - 1])
        values[k] = pick(np.where(mdp.valid, q, fill), axis=1)
    return values


def value_range(mdp: TabularMDP) -> tuple[float, float]:
    """(J*_min, J*_max): smallest and largest H-step values over all policies."""
    lo = float(mdp.rho0 @ optimal_finite_horizon(mdp, maximize=False)[-1])
    hi = float(mdp.rho0 @ optimal_finite_horizon(mdp, maximize=True)[-1])
    return lo, hi


def optimal_q_finite(mdp: TabularMDP) -> np.ndarray:
    """Optimal Q with H steps to go, by backward induction; invalid actions get -inf.

    For an episodic MDP whose episodes all end within H steps (absorbing, zero-reward terminal
    states), this equals the stationary optimal Q at every state, also when gamma = 1, where
    value iteration's stopping rule does not apply. Tic-tac-toe (H = 9) is such a case.
    """
    v = np.zeros(mdp.n_states)
    q = mdp.R.copy()
    for _ in range(mdp.horizon):
        q = mdp.R + mdp.gamma * mdp.expect(v)
        v = np.where(mdp.valid, q, -np.inf).max(axis=1)
    return np.where(mdp.valid, q, -np.inf)


def optimal_q_infinite(mdp: TabularMDP, tol: float = 1e-12, max_iter: int = 100_000) -> np.ndarray:
    """Optimal discounted infinite-horizon Q* by value iteration (needs gamma < 1).

    Stops when the sup-norm change is below ``tol * (1 - gamma) / (2 * gamma)``, which bounds the
    distance to Q* by ``tol``. Invalid actions get -inf.
    """
    if mdp.gamma >= 1.0:
        raise ValueError("infinite-horizon optimisation needs gamma < 1")
    stop = tol * (1.0 - mdp.gamma) / (2.0 * mdp.gamma)
    v = np.zeros(mdp.n_states)
    for _ in range(max_iter):
        q = mdp.R + mdp.gamma * mdp.expect(v)
        v_new = np.where(mdp.valid, q, -np.inf).max(axis=1)
        if np.max(np.abs(v_new - v)) < stop:
            v = v_new
            break
        v = v_new
    else:
        raise RuntimeError("value iteration did not converge")
    q = mdp.R + mdp.gamma * mdp.expect(v)
    return np.where(mdp.valid, q, -np.inf)


def greedy_policy(mdp: TabularMDP, q: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Greedy policy of ``q`` over valid actions, with ties split uniformly.

    Ties are within ``tol * max(1, |max q|)``; splitting them uniformly (not by index) avoids an
    arbitrary bias that would show up as a systematic difference between methods.
    """
    q = np.where(mdp.valid, np.asarray(q, dtype=np.float64), -np.inf)
    best = q.max(axis=1, keepdims=True)
    ties = q >= best - tol * np.maximum(1.0, np.abs(best))
    pi = ties / ties.sum(axis=1, keepdims=True)
    return check_policy(mdp, pi)


def concentrability(d_target: np.ndarray, d_data: np.ndarray) -> float:
    """Single-policy concentrability max_{d_target > 0} d_target / d_data.

    Returns ``inf`` when the data distribution misses a pair the target visits. Both inputs are
    occupancies over the same (S, A) grid.
    """
    d_target = np.asarray(d_target, dtype=np.float64)
    d_data = np.asarray(d_data, dtype=np.float64)
    if d_target.shape != d_data.shape:
        raise ValueError("occupancies must have the same shape")
    if np.any(d_target < 0) or np.any(d_data < 0):
        raise ValueError("occupancies must be non-negative")
    support = d_target > 0
    if not support.any():
        raise ValueError("target occupancy is identically zero")
    if np.any(d_data[support] == 0):
        return float("inf")
    return float(np.max(d_target[support] / d_data[support]))


def check_policies(mdp: TabularMDP, pis: np.ndarray, atol: float = ATOL) -> np.ndarray:
    """Vectorised :func:`offcal.mdp.check_policy` for a stack of policies, shape (K, S, A)."""
    pis = np.asarray(pis, dtype=np.float64)
    if pis.ndim != 3 or pis.shape[1:] != (mdp.n_states, mdp.n_actions):
        raise ValueError(f"policies must have shape (K, {mdp.n_states}, {mdp.n_actions})")
    if not np.all(np.isfinite(pis)) or np.any(pis < 0):
        raise ValueError("policy entries must be finite and non-negative")
    if not np.allclose(pis.sum(axis=2), 1.0, atol=atol, rtol=0):
        raise ValueError("every policy row must sum to 1")
    if np.any(pis[:, ~mdp.valid] > atol):
        raise ValueError("a policy puts probability on an invalid action")
    return pis


def policy_values(mdp: TabularMDP, pis: np.ndarray) -> np.ndarray:
    """J(pi_k) for a stack of K policies (shape (K, S, A)); equal to K calls of
    :func:`policy_value` up to floating-point rounding.

    For dense MDPs all K policies share one backward induction, each step a single transition
    product with K right-hand sides: 2.5 to 8 times faster than a loop for S = 20 to 100 and
    K = 200 to 1,000 in our runs (docs/benchmarks.md). For sparse MDPs that product runs over
    all S * A rows, while a single evaluation first collapses actions into a sparse P_pi, so a
    loop is faster there (2.4 ms against 3.6 ms per policy on tic-tac-toe) and is used instead.
    """
    pis = check_policies(mdp, pis)
    if not isinstance(mdp, FiniteMDP):
        return np.array([policy_value(mdp, p) for p in pis])
    pis_sak = np.ascontiguousarray(pis.transpose(1, 2, 0))  # (S, A, K), matches expect()'s layout
    v = np.zeros((mdp.n_states, pis.shape[0]))
    r = mdp.R[:, :, None]
    for _ in range(mdp.horizon):
        q = mdp.expect(v)
        q *= mdp.gamma
        q += r
        v = np.einsum("sak,sak->sk", pis_sak, q)
    return mdp.rho0 @ v
