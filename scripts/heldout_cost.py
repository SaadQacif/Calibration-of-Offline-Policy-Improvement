"""Cost of the held-out run, measured without any held-out family (preregistration §7.1).

Every main-study method and method 11 run on a random stand-in MDP with a held-out family's
numbers of states and actions, discount and horizon, one dataset at each n of the grid, on one
core. For G1 the stand-in also has G1's numbers of valid pairs (about 2.8 valid actions per state)
and of transitions (about 2.6 successors per valid pair), invalid pairs self-loop, and the
posterior gets the stand-in's support, as method 6 gets G1's (§5). The stand-ins are drawn from
seed streams that no family uses; no held-out MDP is built.

With --method12, only the simulation-calibrated ensemble (method 12) is timed instead.

Usage: OMP_NUM_THREADS=1 python scripts/heldout_cost.py G7 [--n 50 5000] [--method12]
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from offcal import runner
from offcal.constructive import SimulationCalibratedEnsemble, UniformRobustCertificate
from offcal.families import random_sparse
from offcal.sparse import SparseMDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_study import EPS_GRID, N_GRID, methods  # noqa: E402

STREAM = 99  # used by no family
SIZES = {"G2": (6, 2, 2), "G3": (30, 3, 3), "G4": (15, 3, 15), "G5": (64, 4, 4),
         "G6": (50, 5, 2), "G7": (251, 3, 8)}  # |S|, |A|, successors per pair


def g1_like(seed: int = 0) -> SparseMDP:
    rng = np.random.default_rng([STREAM, seed])
    S, A, K = 3381, 9, 8
    valid = np.zeros((S, A), dtype=bool)
    for s in range(S):
        valid[s, rng.choice(A, max(1, min(A, rng.poisson(2.84))), replace=False)] = True
    succ = np.repeat(np.arange(S)[:, None, None], A, axis=1).repeat(K, axis=2)
    probs = np.zeros((S, A, K))
    probs[..., 0] = 1.0  # invalid pairs: self-loop
    for s, a in zip(*np.nonzero(valid), strict=True):
        k = min(K, 1 + rng.poisson(1.63))
        succ[s, a, :k] = rng.choice(S, k, replace=False)
        probs[s, a] = 0.0
        probs[s, a, :k] = rng.dirichlet(np.ones(k))
    R = np.where(valid, rng.uniform(-1.0, 1.0, (S, A)), 0.0)
    return SparseMDP.from_successors(succ, probs, R, np.full(S, 1.0 / S), 1.0, 9, valid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["G1", *SIZES])
    ap.add_argument("--n", type=int, nargs="*", default=list(N_GRID))
    ap.add_argument("--method12", action="store_true")
    args = ap.parse_args()
    if args.family == "G1":
        mdp = g1_like()
        runner.KNOWN_SUPPORT_FAMILIES = frozenset({"standin"})
    else:
        S, A, k = SIZES[args.family]
        mdp = random_sparse(0, S, A, k, stream=STREAM, name=f"stand-in {args.family}")
    runner.FAMILY_IDS["standin"] = STREAM
    served = runner.family_mdp
    runner.family_mdp = lambda fam, rep, reps, gamma=None: (  # type: ignore[assignment]
        (mdp, 0) if fam == "standin" else served(fam, rep, reps, gamma))
    ms = ([SimulationCalibratedEnsemble()] if args.method12
          else methods("F1") + [UniformRobustCertificate()])
    for j, n in enumerate(N_GRID):
        if n not in args.n:
            continue
        t0 = time.perf_counter()
        rows = runner.run_dataset("standin", 2, EPS_GRID[2], j, n, 0, 1000, ms)
        print(json.dumps({
            "family": args.family, "n": n, "seconds": round(time.perf_counter() - t0, 2),
            "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            "slowest": max(rows, key=lambda r: r["seconds"])["method"],
            "slowest_seconds": round(max(r["seconds"] for r in rows), 2),
            "per_method": {r["method"]: round(r["seconds"], 2) for r in rows}}), flush=True)


if __name__ == "__main__":
    main()
