"""Reference and behaviour policies, and the coverage C* of each grid cell (preregistration
§2 and §4.3).

* pi_star: the greedy policy of the optimal discounted Q*, ties split uniformly.
* pi_ref: softmax of Q* at the temperature whose value J(pi_ref) lies a fraction ``frac``
  (default one half) of the way from J(uniform) to J(pi_star).
* pi_b(eps) = (1 - eps) pi_ref + eps uniform.
* C*(eps) = max over pairs that pi_star visits of d^{pi_star}(s, a) / d^{pi_b(eps)}(s, a).

All of these depend only on the MDP, never on data or on a method.
"""

from __future__ import annotations

import math

import numpy as np

from .exact import (
    concentrability,
    greedy_policy,
    occupancy,
    optimal_q_finite,
    optimal_q_infinite,
    policy_value,
)
from .mdp import TabularMDP, check_policy, mixture_policy, uniform_policy


def optimal_q(mdp: TabularMDP) -> np.ndarray:
    """Q* used to define pi_star and pi_ref: the optimal discounted Q when gamma < 1, and the
    optimal Q with H steps to go when gamma = 1 (episodic families, see
    :func:`offcal.exact.optimal_q_finite`)."""
    return optimal_q_infinite(mdp) if mdp.gamma < 1.0 else optimal_q_finite(mdp)


def optimal_policy(mdp: TabularMDP) -> np.ndarray:
    """Greedy policy of Q* (:func:`optimal_q`), ties split uniformly."""
    return greedy_policy(mdp, optimal_q(mdp))


def softmax_policy(mdp: TabularMDP, q: np.ndarray, temperature: float) -> np.ndarray:
    """pi(a | s) proportional to exp(q(s, a) / temperature) over valid actions.

    Computed with the row maximum subtracted, so it is stable for any temperature > 0.
    """
    if not temperature > 0:
        raise ValueError("temperature must be positive")
    z = np.where(mdp.valid, np.asarray(q, dtype=np.float64), -np.inf)
    z = (z - z.max(axis=1, keepdims=True)) / temperature
    w = np.exp(z)  # exp(-inf) = 0 on invalid actions
    return check_policy(mdp, w / w.sum(axis=1, keepdims=True))


def reference_policy(mdp: TabularMDP, frac: float = 0.5, rel_tol: float = 1e-10,
                     max_iter: int = 200) -> tuple[np.ndarray, float]:
    """(pi_ref, temperature) with J(pi_ref) = J(uniform) + frac (J(pi_star) - J(uniform)).

    The temperature is found by bisection on log(temperature). J is continuous in the
    temperature and tends to J(pi_star) as the temperature goes to 0 and to J(uniform) as it
    grows, so a solution exists between the bracket ends once their values straddle the target
    (intermediate value theorem). Bisection keeps the sign change, so it returns a solution even
    if J is not monotone in the temperature. The result is within ``rel_tol`` of the target,
    relative to J(pi_star) - J(uniform).

    If J(pi_star) - J(uniform) is below 1e-12 there is nothing to interpolate and the uniform
    policy is returned with temperature inf.
    """
    if not 0.0 < frac < 1.0:
        raise ValueError("frac must lie in (0, 1)")
    q = optimal_q(mdp)
    j_star = policy_value(mdp, greedy_policy(mdp, q))
    j_unif = policy_value(mdp, uniform_policy(mdp))
    gap = j_star - j_unif
    if gap < 1e-12:
        return uniform_policy(mdp), math.inf
    target = j_unif + frac * gap
    q_valid = q[mdp.valid]
    scale = max(float(q_valid.max() - q_valid.min()), 1e-12)
    lo, hi = math.log(scale * 1e-8), math.log(scale * 1e8)  # nearly greedy, nearly uniform

    def excess(log_t: float) -> float:
        return policy_value(mdp, softmax_policy(mdp, q, math.exp(log_t))) - target

    f_lo, f_hi = excess(lo), excess(hi)
    if not (f_lo >= 0 >= f_hi):
        raise RuntimeError("temperature bracket does not straddle the target value")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = excess(mid)
        if abs(f_mid) <= rel_tol * gap:
            return softmax_policy(mdp, q, math.exp(mid)), math.exp(mid)
        if f_mid > 0:
            lo = mid
        else:
            hi = mid
    raise RuntimeError("bisection did not reach the tolerance")


def behaviour_policy(pi_ref: np.ndarray, mdp: TabularMDP, eps: float) -> np.ndarray:
    """pi_b(eps) = (1 - eps) pi_ref + eps uniform over valid actions."""
    return mixture_policy(mdp, pi_ref, eps)


def cell_coverage(mdp: TabularMDP, pi_ref: np.ndarray, eps: float,
                  pi_star: np.ndarray | None = None) -> float:
    """C* of the cell (MDP, eps): concentrability of pi_star with respect to pi_b(eps)."""
    pi_star = optimal_policy(mdp) if pi_star is None else pi_star
    return concentrability(occupancy(mdp, pi_star),
                           occupancy(mdp, behaviour_policy(pi_ref, mdp, eps)))
