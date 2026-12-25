"""Off-policy estimators of J(pi_e) from H-step trajectories of a behaviour policy (step 6).

Every estimator returns one number per trajectory where that makes sense, so that confidence
methods (steps 7 and 8) can build intervals from the per-trajectory values; the point estimate is
their mean. The self-normalised (weighted) estimators are ratios and return only a point
estimate.

Notation: rho_t = pi_e(a_t | s_t) / pi_b(a_t | s_t) is the per-step importance ratio, with pi_b
taken from the logged propensities, and w_{0:t} = rho_0 ... rho_t its running product.

Assumption shared by all of them: pi_e(a | s) > 0 only where pi_b(a | s) > 0 (support). Without
it the unweighted estimators are biased and no data can reveal that, because the unsupported
actions are never logged; :func:`support_violation` measures how much pi_e puts there.

References: Precup, Sutton and Singh (2000) for importance sampling and its per-decision form;
Jiang and Li (2016) for the doubly robust estimator in this finite-horizon form.
"""

from __future__ import annotations

import numpy as np

from .data import Trajectories


def step_ratios(traj: Trajectories, pi_e: np.ndarray) -> np.ndarray:
    """rho[i, t] = pi_e(a_t | s_t) / pi_b(a_t | s_t), shape (n, H)."""
    return pi_e[traj.states[:, :-1], traj.actions] / traj.propensities


def cumulative_weights(traj: Trajectories, pi_e: np.ndarray) -> np.ndarray:
    """w[i, t] = rho_0 ... rho_t, shape (n, H)."""
    return np.cumprod(step_ratios(traj, pi_e), axis=1)


def _discounts(traj: Trajectories) -> np.ndarray:
    return traj.gamma ** np.arange(traj.horizon)


def is_values(traj: Trajectories, pi_e: np.ndarray) -> np.ndarray:
    """Trajectory-wise importance sampling, w_{0:H-1} G_i. Unbiased under support."""
    return cumulative_weights(traj, pi_e)[:, -1] * traj.returns()


def pdis_values(traj: Trajectories, pi_e: np.ndarray) -> np.ndarray:
    """Per-decision importance sampling, sum_t gamma^t w_{0:t} r_t. Unbiased under support; each
    reward is weighted only by the ratios up to its own step."""
    return (cumulative_weights(traj, pi_e) * traj.rewards) @ _discounts(traj)


def wis(traj: Trajectories, pi_e: np.ndarray) -> float:
    """Weighted (self-normalised) importance sampling, sum_i w_i G_i / sum_i w_i.

    Biased for finite n but consistent, and always inside the range of observed returns. If every
    weight is zero (no trajectory pi_e could have produced), the estimate is undefined: NaN.
    """
    w = cumulative_weights(traj, pi_e)[:, -1]
    total = w.sum()
    return float(w @ traj.returns() / total) if total > 0 else float("nan")


def wpdis(traj: Trajectories, pi_e: np.ndarray) -> float:
    """Weighted per-decision importance sampling: at each step t the rewards are averaged with
    weights w_{0:t} normalised over trajectories. Biased, consistent. Steps where every weight is
    zero contribute nothing (no data on what pi_e earns there)."""
    w = cumulative_weights(traj, pi_e)
    totals = w.sum(axis=0)
    safe = np.where(totals > 0, totals, 1.0)
    per_step = np.where(totals > 0, (w * traj.rewards).sum(axis=0) / safe, 0.0)
    return float(per_step @ _discounts(traj))


def dr_values(traj: Trajectories, pi_e: np.ndarray, q_hat: np.ndarray) -> np.ndarray:
    """Doubly robust estimator with a fixed model q_hat (Jiang and Li, 2016).

    ``q_hat[k, s, a]`` estimates the value of taking a with k steps to go and following pi_e
    afterwards, in the layout of :func:`offcal.exact.finite_horizon_q` (shape (H + 1, S, A)). Per
    trajectory:

        sum_t gamma^t [ w_{0:t} (r_t - q_hat_{H-t}(s_t, a_t)) + w_{0:t-1} v_hat_{H-t}(s_t) ],

    with v_hat_k(s) = sum_a pi_e(a | s) q_hat_k(s, a) and w_{0:-1} = 1. For any q_hat that does
    not depend on the same data, it is unbiased under support; with the true q of pi_e it removes
    the variance due to the behaviour policy's action choices. A q_hat fitted on the same data
    breaks the first property; cross-fitting is a choice for the methods that use it.
    """
    H = traj.horizon
    if q_hat.shape[0] != H + 1 or q_hat.shape[1:] != pi_e.shape:
        raise ValueError(f"q_hat must have shape {(H + 1, *pi_e.shape)}")
    w = cumulative_weights(traj, pi_e)
    w_prev = np.hstack([np.ones((traj.n, 1)), w[:, :-1]])
    steps_to_go = H - np.arange(H)  # k = H - t
    s, a = traj.states[:, :-1], traj.actions
    q_sa = q_hat[steps_to_go[None, :], s, a]
    v_hat = np.einsum("ksa,sa->ks", q_hat, pi_e)
    v_s = v_hat[steps_to_go[None, :], s]
    return (w * (traj.rewards - q_sa) + w_prev * v_s) @ _discounts(traj)


def support_violation(pi_e: np.ndarray, pi_b: np.ndarray, d_e: np.ndarray | None = None) -> float:
    """Probability mass pi_e puts on actions pi_b never takes.

    Without ``d_e``, the largest such mass over states; with an occupancy d_e(s) of pi_e
    (any non-negative weights over states), its weighted total. Zero means the support
    assumption of every estimator here holds.
    """
    off = np.where(pi_b > 0, 0.0, pi_e).sum(axis=1)
    return float(off.max()) if d_e is None else float(np.asarray(d_e) @ off)


def effective_sample_size(traj: Trajectories, pi_e: np.ndarray) -> float:
    """Kish effective sample size of the trajectory weights, (sum w)^2 / sum w^2.

    Equals n when every weight is equal and falls towards 1 when a few trajectories carry all the
    weight, which is what happens to importance sampling over long horizons when pi_e and pi_b
    differ. A diagnostic only: it is not used by any decision rule.
    """
    w = cumulative_weights(traj, pi_e)[:, -1]
    sq = float(w @ w)
    return float(w.sum() ** 2 / sq) if sq > 0 else 0.0
