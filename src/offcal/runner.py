"""Experiment runner: one row per (cell, dataset, method), with the exact truth alongside
(roadmap step 9; preregistration §2, §6 and §7).

The runner, not the methods, holds the true MDP. For each dataset it draws the data from a seed
that depends only on (family, eps, n, replicate), builds the shared candidate from the first
half, computes the exact Delta, and asks every method for its bounds. Rows are plain dicts so
they can be written to CSV and summarised without the code that produced them.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy import stats

from .benchmark import candidate_policy, make_problem
from .coverage import behaviour_policy, optimal_policy, reference_policy
from .data import dataset_rng, sample_trajectories
from .exact import (
    concentrability,
    infinite_horizon_values,
    occupancy,
    policy_value,
    value_range,
)
from .families import f1, f2, f3
from .mdp import FiniteMDP

DELTAS = (0.01, 0.05, 0.10, 0.20)
DRAWS = 50  # MDP draws per cell for random families (preregistration §3)
FAMILY_IDS = {"F1": 1, "F2": 2, "F3": 3}
DATA_ROOT, METHOD_ROOT = 20261218, 20261219  # seed roots for data and for method randomness
Z = stats.norm.ppf(0.975)


def family_mdp(family: str, replicate: int, reps: int) -> tuple[FiniteMDP, int]:
    """The MDP for one replicate and its draw index (0 for fixed families). Random families
    spread ``reps`` datasets over 50 draws: draw = replicate // (reps / 50)."""
    if family == "F1":
        per_draw = max(reps // DRAWS, 1)
        draw = replicate // per_draw
        return _f1(draw), draw
    if family in ("F2", "F3"):
        return _fixed(family), 0
    raise ValueError(f"unknown or held-out family {family!r}: the runner serves F1 to F3 only")


@cache
def _f1(draw: int) -> FiniteMDP:
    return f1(draw)


@cache
def _fixed(name: str) -> FiniteMDP:
    return {"F2": f2, "F3": f3}[name]()


@dataclass
class _MDPFacts:
    pi_ref: np.ndarray
    pi_star: np.ndarray
    value_lo: float
    value_hi: float


_FACTS: dict[int, _MDPFacts] = {}


def _facts(mdp: FiniteMDP) -> _MDPFacts:
    key = id(mdp)  # MDPs are cached above, so identity is stable within a run
    if key not in _FACTS:
        lo, hi = value_range(mdp)
        _FACTS[key] = _MDPFacts(reference_policy(mdp)[0], optimal_policy(mdp), lo, hi)
    return _FACTS[key]


def run_dataset(family: str, eps_index: int, eps: float, n_index: int, n: int, replicate: int,
                reps: int, methods: list, deltas: Iterable[float] = DELTAS) -> list[dict]:
    """All methods on one dataset; one row per method.

    Track A methods (with ``lower_bounds``) bound the improvement of the shared candidate. Track B
    methods (with ``fit``) return their own policy and bounds; their rows carry the improvement of
    that policy, both for the study's target J and for the infinite-horizon value rho that their
    own guarantee is stated for (``rho_delta_true``).
    """
    deltas = np.asarray(tuple(deltas), dtype=np.float64)
    mdp, draw = family_mdp(family, replicate, reps)
    facts = _facts(mdp)
    pi_b = behaviour_policy(facts.pi_ref, mdp, eps)
    fid = FAMILY_IDS[family]
    data = sample_trajectories(mdp, pi_b, n, dataset_rng(DATA_ROOT, fid, eps_index, n_index,
                                                         replicate))
    cand, cert = data.split(0.5)
    problem = make_problem(mdp, pi_b)
    pi_c = candidate_policy(problem, cand)
    delta_true = policy_value(mdp, pi_c) - policy_value(mdp, pi_b)
    d_b = occupancy(mdp, pi_b)
    base = {
        "family": family, "draw": draw, "eps": eps, "n": n, "replicate": replicate,
        "cstar": concentrability(occupancy(mdp, facts.pi_star), d_b),
        "c_candidate": concentrability(occupancy(mdp, pi_c), d_b),
        "delta_true": delta_true, "value_range": facts.value_hi - facts.value_lo,
    }
    rows = []
    for k, method in enumerate(methods):
        rng = dataset_rng(METHOD_ROOT, fid, eps_index, n_index, replicate, k)
        t0 = time.perf_counter()
        if hasattr(method, "fit"):
            pi, lb = method.fit(problem, data, deltas, rng)
            seconds = time.perf_counter() - t0
            rho = mdp.rho0 @ (infinite_horizon_values(mdp, pi)
                              - infinite_horizon_values(mdp, pi_b))
            row = dict(base, track="B", method=method.name, seconds=seconds,
                       delta_true=policy_value(mdp, pi) - policy_value(mdp, pi_b),
                       rho_delta_true=float(rho),
                       c_candidate=concentrability(occupancy(mdp, pi), d_b))
        else:
            lb = method.lower_bounds(problem, cert, data, pi_c, deltas, rng)
            row = dict(base, track="A", method=method.name, seconds=time.perf_counter() - t0)
        row.update({f"lb_{d:g}": float(v) for d, v in zip(deltas, lb, strict=True)})
        rows.append(row)
    return rows


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (preregistration §3)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = z * z / n
    centre = (p + c / 2) / (1 + c)
    half = z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return float(centre - half), float(centre + half)


def summarise(rows: list[dict], delta: float = 0.05,
              keys: tuple[str, ...] = ("family", "eps", "n", "method"),
              where: Callable[[dict], bool] = lambda r: True) -> list[dict]:
    """Bound-miss rate, FIR, certification rate and power per group, with Wilson intervals
    (preregistration §2).

    A miss is a bound above the true Delta. A certification is false when the true Delta is at
    most 1e-9 x the value range; power is the certification rate among datasets whose Delta is at
    least 0.1 x the value range.
    """
    col = f"lb_{delta:g}"
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if where(r):
            groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        cert = np.array([r[col] > 0 for r in rs])
        false = cert & np.array([r["delta_true"] <= 1e-9 * r["value_range"] for r in rs])
        big = np.array([r["delta_true"] >= 0.1 * r["value_range"] for r in rs])
        miss = np.array([r[col] > r["delta_true"] for r in rs])
        lo, hi = wilson(int(false.sum()), len(rs))
        mlo, mhi = wilson(int(miss.sum()), len(rs))
        out.append(dict(zip(keys, key, strict=True), datasets=len(rs),
                        bmr=miss.mean(), bmr_lo=mlo, bmr_hi=mhi,
                        fir=false.mean(), fir_lo=lo, fir_hi=hi, certified=cert.mean(),
                        no_improvement=float(np.mean(
                            [r["delta_true"] <= 1e-9 * r["value_range"] for r in rs])),
                        power=float(cert[big].mean()) if big.any() else float("nan"),
                        power_n=int(big.sum()),
                        cstar=float(np.median([r["cstar"] for r in rs])),
                        seconds=float(np.mean([r["seconds"] for r in rs]))))
    return out
