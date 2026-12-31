"""Cost of the focused confirmatory study, measured on stand-ins only (docs/SCOPE_REFINEMENT.md).

Each retained method runs on random stand-in MDPs with the numbers of states, actions and
successors of G2 to G6, drawn from a seed stream that no family uses, at every sample size, on one
core, without the GPU. Method 12 is timed on the stand-ins of G2, G3 and G4, where it runs. No
held-out MDP is built and no held-out data are drawn.

Usage: OMP_NUM_THREADS=1 python scripts/confirmatory_cost.py [--datasets 10]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from offcal import runner
from offcal.certifiers import DirichletPosterior, EnsembleLCB, HCOPEBernstein, RobustModelBound
from offcal.constructive import SimulationCalibratedEnsemble
from offcal.families import random_sparse

STREAM = 98  # used by no family
SIZES = {"G2": (6, 2, 2), "G3": (30, 3, 3), "G4": (15, 3, 15), "G5": (64, 4, 4), "G6": (50, 5, 2)}
N_GRID = (50, 200, 1000, 5000)
EPS = 0.5


def methods(family: str) -> list:
    ms = [HCOPEBernstein(), DirichletPosterior(n_samples=1999),
          EnsembleLCB(shared_target=True), EnsembleLCB(shared_target=False), RobustModelBound()]
    return ms + [SimulationCalibratedEnsemble()] if family in ("G2", "G3", "G4") else ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = []
    served = runner.family_mdp
    runner.FAMILY_IDS["standin"] = STREAM
    for fam, (S, A, k) in SIZES.items():
        mdp = random_sparse(0, S, A, k, stream=STREAM, name=f"stand-in {fam}")
        runner._FACTS.clear()  # keyed by object identity, which a new stand-in may reuse
        runner.family_mdp = lambda f, rep, reps, gamma=None, m=mdp: (  # type: ignore
            (m, 0) if f == "standin" else served(f, rep, reps, gamma))
        for j, n in enumerate(N_GRID):
            per: dict[str, list[float]] = {}
            t0 = time.perf_counter()
            for r in range(args.datasets):
                for row in runner.run_dataset("standin", 2, EPS, j, n, r, 1000, methods(fam)):
                    per.setdefault(row["method"], []).append(row["seconds"])
            wall = (time.perf_counter() - t0) / args.datasets
            rec = {"family": fam, "n": n, "seconds_per_dataset": round(wall, 3),
                   "per_method": {m: round(float(np.mean(v)), 4) for m, v in per.items()}}
            out.append(rec)
            print(json.dumps(rec), flush=True)
    runner.family_mdp = served
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
