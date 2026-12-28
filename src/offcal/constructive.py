"""Exploratory constructive methods 11 and 12 (preregistration §5a; roadmap step 12).

Method 11 certifies a policy chosen on the same data with a bound that holds for every policy at
once, so no split is needed. Method 12 picks the ensemble's nominal level by a parametric double
bootstrap in a model fitted to the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import sparsemodels
from .benchmark import Problem, _greedy, candidate_policy, empirical_mdp
from .certifiers import (
    EnsembleLCB,
    RobustModelBound,
    kernels_from_counts,
    l1_worst_expectation,
    weissman_radius,
)
from .data import Trajectories, sample_trajectories, transition_counts
from .exact import policy_value

CANDIDATE_DELTA = 0.05


def robust_greedy_policy(problem: Problem, p_hat: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Greedy (ties uniform) for the robust optimal Q-function with H steps to go: backward
    induction that maximises over valid actions and minimises over the L1 set."""
    u = problem.entry_reward if problem.entry_reward is not None else np.zeros(problem.n_states)
    v = np.zeros(problem.n_states)
    q = problem.pair_reward
    for _ in range(problem.horizon):
        q = problem.pair_reward + l1_worst_expectation(p_hat, radius, u + problem.gamma * v)
        v = np.where(problem.valid, q, -np.inf).max(axis=1)
    return _greedy(problem, q)


@dataclass(frozen=True)
class UniformRobustCertificate:
    """Method 11: the robust-greedy policy of the whole dataset, certified by method 10's bound
    on the whole dataset. Method 10's event (true kernel inside the L1 set) bounds every policy at
    once, so choosing the policy on the same data costs nothing in validity."""

    name: str = "robust_uniform"

    def fit(self, problem: Problem, data: Trajectories, deltas: np.ndarray,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        S, A = problem.n_states, problem.n_actions
        if sparsemodels.use_sparse(S):
            counts_sp = sparsemodels.sparse_counts(data, S, A)
            n_sa = np.asarray(counts_sp.sum(axis=1)).reshape(S, A)
            radius = weissman_radius(n_sa, S, A, CANDIDATE_DELTA, int(n_sa.sum()))
            q = sparsemodels.robust_greedy_q_sparse(problem, sparsemodels.mle_matrix(counts_sp),
                                                    radius.ravel())
            pi = _greedy(problem, q)
        else:
            counts = transition_counts(data, S, A).astype(np.float64)
            n_sa = counts.sum(axis=2)
            p_hat = kernels_from_counts(counts[None], S, A)[0]
            radius = weissman_radius(n_sa, S, A, CANDIDATE_DELTA, int(n_sa.sum()))
            pi = robust_greedy_policy(problem, p_hat, radius)
        lb = RobustModelBound().lower_bounds(problem, data, data, pi, deltas, rng)
        return pi, lb


LEVELS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)


def calibrated_levels(sim_miss: np.ndarray, deltas: np.ndarray,
                      levels: tuple[float, ...] = LEVELS) -> np.ndarray:
    """For each target delta, the largest level whose simulated miss rate is at most delta, or
    NaN if none is. ``sim_miss`` has one rate per level."""
    out = np.full(len(deltas), np.nan)
    for i, d in enumerate(deltas):
        ok = [lv for lv, m in zip(levels, sim_miss, strict=True) if m <= d]
        if ok:
            out[i] = max(ok)
    return out


@dataclass(frozen=True)
class SimulationCalibratedEnsemble:
    """Method 12: the independent-target ensemble at a nominal level chosen by a parametric
    double bootstrap. ``n_sim`` synthetic datasets are drawn from the maximum-likelihood MDP of
    the whole dataset; each goes through the split, the shared candidate rule and the ensemble,
    and its truth is the exact Delta in that MDP."""

    name: str = "ensemble_calibrated"
    n_sim: int = 100

    def simulated_miss(self, problem: Problem, data: Trajectories,
                       rng: np.random.Generator) -> np.ndarray:
        S, A = problem.n_states, problem.n_actions
        counts = (sparsemodels.sparse_counts(data, S, A) if sparsemodels.use_sparse(S)
                  else transition_counts(data, S, A))
        model = empirical_mdp(problem, counts)
        ens = EnsembleLCB(shared_target=False)
        levels = np.asarray(LEVELS)
        misses = np.zeros(len(LEVELS))
        jb = policy_value(model, problem.pi_b)
        for _ in range(self.n_sim):
            sim = sample_trajectories(model, problem.pi_b, data.n, rng)
            cand, cert = sim.split(0.5)
            pi_c = candidate_policy(problem, cand)
            truth = policy_value(model, pi_c) - jb
            lb = ens.lower_bounds(problem, cert, sim, pi_c, levels, rng)
            misses += lb > truth
        return misses / self.n_sim

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        deltas = np.asarray(deltas, dtype=np.float64)
        sim_miss = self.simulated_miss(problem, data, rng)
        chosen = calibrated_levels(sim_miss, deltas)
        bounds = EnsembleLCB(shared_target=False).lower_bounds(
            problem, cert, data, pi_c, np.asarray(LEVELS), rng)
        out = np.full(len(deltas), -np.inf)
        for i, lv in enumerate(chosen):
            if not np.isnan(lv):
                out[i] = bounds[LEVELS.index(float(lv))]
        return out
