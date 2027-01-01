"""The reusable calibration benchmark (roadmap step 15).

Plug in a certifier, get its bound-miss rate, false-improvement rate, power and calibration
curve against exact truth, on the study's grid. Two sets of problems are served: the development
families F1 to F3, whose datasets, candidates and exact values are those of the development study
(:mod:`offcal.runner`), and the seven held-out arms G2 to G6 of the confirmatory study, whose
datasets are those of :mod:`offcal.confirmatory`. A number produced here is therefore comparable
with the corresponding study's tables. The two sets are separate suites with separate versions,
and one call serves one of them.

Every row and every report carries :data:`SUITE_VERSION`. It is the protocol version followed by
a fingerprint of the numbers that define the suite: every transition kernel, reward, start
distribution, horizon and discount of every development MDP (all 50 draws of F1), and every
behaviour policy of the eps grid. Any change to a family, to the reference-policy rule or to the
grid changes the fingerprint, so two results with the same version were computed on the same
problems. The held-out suite's version is built the same way from G2 and G5, the 50 draws
of G3 and of G6, and the first draw of every cell of the three G4 arms (G4 draws a fresh MDP for
every dataset, so the fingerprint samples each arm's generator once per cell), and carries an
``h`` before its fingerprint. The held-out arms are served only where the runner allows them:
with the ``preregistration-v1.0`` tag present and the frozen files unchanged since it.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable, Sequence
from functools import cache
from multiprocessing import Pool

import numpy as np

from . import confirmatory as cf
from .benchmark import candidate_policy, make_problem
from .coverage import behaviour_policy, reference_policy
from .data import dataset_rng, sample_trajectories, transition_counts
from .exact import concentrability, occupancy, policy_value
from .mdp import FiniteMDP
from .runner import DRAWS, TIME_LIMIT, _f1, _fixed, run_dataset, summarise, wilson

PROTOCOL = 1  # raised by hand when the candidate rule, the seeds or the metrics change
FAMILIES = ("F1", "F2", "F3")
HELDOUT = cf.ARMS  # G2, G3, G4, G4c0.1, G4c10, G5, G6
EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)
CURVE_DELTAS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)


def _canonical(x) -> bytes:
    """Bytes of an array rounded to 10 decimals, with -0.0 mapped to 0.0, so that the
    fingerprint does not depend on the last bits of a floating-point computation."""
    a = np.round(np.asarray(x, dtype=np.float64), 10) + 0.0
    return a.shape.__repr__().encode() + a.tobytes()


def _mdp_bytes(mdp: FiniteMDP, pi_ref: np.ndarray | None = None) -> list[bytes]:
    parts = [np.asarray(mdp.P), np.asarray(mdp.R), np.asarray(mdp.rho0),
             np.asarray(mdp.valid, dtype=np.float64), np.array([mdp.gamma, mdp.horizon])]
    u = getattr(mdp, "entry_reward", None)
    if u is not None:
        parts.append(np.asarray(u))
    if pi_ref is None:
        pi_ref = reference_policy(mdp)[0]
    parts += [behaviour_policy(pi_ref, mdp, eps) for eps in EPS_GRID]
    return [_canonical(p) for p in parts]


@cache
def fingerprint() -> str:
    """SHA-256 over the canonical bytes of every development MDP and behaviour policy."""
    h = hashlib.sha256()
    h.update(_canonical(EPS_GRID) + _canonical(N_GRID))
    mdps = [("F1", d, _f1(d)) for d in range(DRAWS)] + [(f, 0, _fixed(f)) for f in ("F2", "F3")]
    for name, draw, mdp in mdps:
        h.update(f"{name}:{draw}".encode())
        for b in _mdp_bytes(mdp):
            h.update(b)
    return h.hexdigest()[:12]


@cache
def heldout_fingerprint() -> str:
    """SHA-256 over the canonical bytes of the held-out MDPs named in the module docstring."""
    h = hashlib.sha256()
    h.update(_canonical(EPS_GRID) + _canonical(N_GRID))
    for arm in HELDOUT:
        if arm in ("G2", "G5"):
            envs = [cf.environment(arm, 0, 0, 0)]
        elif arm in ("G3", "G6"):
            per = cf.R // cf.DRAWS
            envs = [cf.environment(arm, 0, 0, d * per) for d in range(cf.DRAWS)]
        else:
            envs = [cf.environment(arm, e, j, 0)
                    for e in range(len(EPS_GRID)) for j in range(len(N_GRID))]
        for env in envs:
            h.update(f"{arm}:{env.draw}".encode())
            for b in _mdp_bytes(env.mdp, env.pi_ref):
                h.update(b)
    return h.hexdigest()[:12]


def suite_version(heldout: bool = False) -> str:
    """The development suite's version, or with ``heldout`` the held-out suite's."""
    return f"{PROTOCOL}-h{heldout_fingerprint()}" if heldout else f"{PROTOCOL}-{fingerprint()}"


class _Placeholder:
    """Takes a position in the method list without running (see ``position`` in evaluate)."""

    name = "placeholder"

    def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
        return np.full(len(deltas), -np.inf)


def heldout_rows(certifier, arm: str, e: int, j: int, r: int, deltas: Sequence[float],
                 position: int = 0) -> list[dict]:
    """One Track A certifier on one dataset of a held-out arm, with the confirmatory study's
    dataset, candidate and exact truth. The certifier's random generator is the study's stream
    for method ``position``; at the position a method has in ``offcal.confirmatory.ALL_METHODS``,
    its row is the study's, bit for bit."""
    if hasattr(certifier, "fit"):
        raise ValueError("the held-out suite serves Track A certifiers only")
    env = cf.environment(arm, e, j, r)
    mdp, eps, n = env.mdp, EPS_GRID[e], N_GRID[j]
    pi_b = behaviour_policy(env.pi_ref, mdp, eps)
    fid = cf.FAMILY_IDS[arm]
    data = sample_trajectories(mdp, pi_b, n, dataset_rng(cf.DATA_ROOT, fid, e, j, r))
    cand, cert = data.split(0.5)
    problem = make_problem(mdp, pi_b)
    pi_c = candidate_policy(problem, cand)
    d_b, d_c = occupancy(mdp, pi_b), occupancy(mdp, pi_c)
    tried = transition_counts(cert, mdp.n_states, mdp.n_actions).sum(axis=2) > 0
    row = {"family": arm, "draw": env.draw, "eps": eps, "n": n, "replicate": r,
           "cstar": float(concentrability(occupancy(mdp, env.pi_star), d_b)),
           "c_candidate": concentrability(d_c, d_b),
           "delta_true": policy_value(mdp, pi_c) - policy_value(mdp, pi_b),
           "value_range": env.value_hi - env.value_lo,
           "cert_misses_support": bool(np.any((d_c > 0) & ~tried)),
           "track": "A", "method": certifier.name}
    rng = dataset_rng(cf.METHOD_ROOT, fid, e, j, r, position)
    t0 = time.perf_counter()
    error = ""
    try:
        lb = np.asarray(certifier.lower_bounds(problem, cert, data, pi_c, np.asarray(deltas), rng),
                        dtype=np.float64)
    except Exception as exc:  # noqa: BLE001 (any crash is a failure)
        error, lb = repr(exc), np.full(len(deltas), np.nan)
    seconds = time.perf_counter() - t0
    failed = bool(error) or bool(np.any(np.isnan(lb) | (lb == np.inf))) or seconds > TIME_LIMIT
    row.update(seconds=seconds, failed=failed, error=error)
    row.update({f"lb_{d:g}": float(v) for d, v in zip(deltas, lb, strict=True)})
    return [row]


def _job(args):
    certifier, family, e, j, reps, r, deltas, position = args
    if family in HELDOUT:
        return heldout_rows(certifier, family, e, j, r, deltas, position)
    methods = [_Placeholder()] * position + [certifier]
    rows = run_dataset(family, e, EPS_GRID[e], j, N_GRID[j], r, reps, methods, deltas)
    return [row for row in rows if row["method"] != _Placeholder.name]


def evaluate(certifier, families: Sequence[str] = FAMILIES,
             eps_index: Iterable[int] | None = None, n_index: Iterable[int] | None = None,
             reps: int = 1000, workers: int = 1,
             deltas: Sequence[float] = CURVE_DELTAS, position: int = 0) -> list[dict]:
    """Run one certifier on every chosen cell, ``reps`` datasets per cell; one row per dataset.

    ``certifier`` implements :class:`offcal.benchmark.Certifier` (Track A: bounds for the shared
    candidate) or, on the development families only, has ``fit`` (Track B: its own policy and
    bounds). ``families`` are all development families or all held-out arms (:data:`HELDOUT`),
    which are two suites with two versions. Its random generator is the study's stream for method
    ``position`` (0 by default); with the position a method has in the study's list, its rows are
    those of the study, bit for bit. With ``workers > 1`` it must be picklable. On a held-out arm
    the study draws ``reps`` = 1,000 datasets per cell, and G3 and G6 share one MDP among each
    run of 20 replicates.
    """
    for f in families:
        if f not in FAMILIES and f not in HELDOUT:
            raise ValueError(f"unknown family {f!r}: the suite serves {FAMILIES + HELDOUT}")
    heldout = any(f in HELDOUT for f in families)
    if heldout and not all(f in HELDOUT for f in families):
        raise ValueError("development families and held-out arms are separate suites; "
                         "evaluate them in separate calls")
    es = list(range(len(EPS_GRID))) if eps_index is None else list(eps_index)
    ns = list(range(len(N_GRID))) if n_index is None else list(n_index)
    jobs = [(certifier, f, e, j, reps, r, tuple(deltas), position)
            for f in families for e in es for j in ns for r in range(reps)]
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(_job, jobs, chunksize=8)
    else:
        out = [_job(job) for job in jobs]
    version = suite_version(heldout)
    rows = [dict(row, suite_version=version) for rows in out for row in rows]
    return rows


def calibration_curve(rows: list[dict], deltas: Sequence[float] = CURVE_DELTAS,
                      by: str | None = "family") -> list[dict]:
    """Bound-miss rate at each nominal level, pooled over cells (or per value of ``by``).

    A calibrated method lies on or below the diagonal: its miss rate at level delta is at most
    delta. Failed rows count as no claim, as in the study's primary analysis.
    """
    groups: dict[object, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[by] if by else "all", []).append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        for d in deltas:
            col = f"lb_{d:g}"
            miss = sum((not r.get("failed", False)) and r[col] > r["delta_true"] for r in rs)
            lo, hi = wilson(int(miss), len(rs))
            out.append({"group": key, "delta": d, "datasets": len(rs), "bmr": miss / len(rs),
                        "bmr_lo": lo, "bmr_hi": hi})
    return out


def report(rows: list[dict], delta: float = 0.05) -> dict:
    """Per-cell table, calibration curve and headline numbers for one certifier's rows."""
    versions = {r["suite_version"] for r in rows}
    if len(versions) != 1:
        raise ValueError(f"rows come from different suite versions: {sorted(versions)}")
    cells = summarise(rows, delta=delta, keys=("family", "eps", "n", "method"))
    col = f"lb_{delta:g}"
    miss = sum((not r.get("failed", False)) and r[col] > r["delta_true"] for r in rows)
    lo, hi = wilson(int(miss), len(rows))
    worst = max(cells, key=lambda c: c["bmr_lo"])
    big = [r for r in rows if r["delta_true"] >= 0.1 * r["value_range"]]
    power = float(np.mean([(not r.get("failed", False)) and r[col] > 0 for r in big])) \
        if big else float("nan")
    return {
        "suite_version": versions.pop(), "delta": delta, "datasets": len(rows),
        "bmr": miss / len(rows), "bmr_lo": lo, "bmr_hi": hi,
        "worst_cell": {k: worst[k] for k in ("family", "eps", "n", "bmr", "bmr_lo", "bmr_hi")},
        "cells_above_delta": sum(c["bmr_lo"] > delta for c in cells),
        "power": power, "cells": cells, "curve": calibration_curve(rows),
    }
