"""Exact coverage C* for held-out families G1 to G7 and the H1 minimum-data check (step 5).

Writes tests/fixtures/heldout_coverage.json and prints a Markdown summary. Only C* is computed:
it depends on the MDP and the behaviour policy, never on data or on a certification method, so
the preregistration allows it before the freeze (§3, minimum data). This script imports no
certification code.

Low-coverage datasets per family are counted as in the preregistration: a (family, eps, n) cell
holds R = 1,000 datasets and there are four values of n. For G3 and G6 each cell's datasets come
from 50 MDP draws, 20 per draw; for G4 every dataset has its own draw (draw i serves dataset i of
every cell). A dataset is low-coverage when its own MDP has C* >= 10 at that eps.

Usage: python scripts/heldout_coverage.py
"""

import json
from pathlib import Path

import numpy as np

from offcal.coverage import cell_coverage, optimal_policy, reference_policy
from offcal.heldout import g2, g3, g4, g4_reference_policy, g5, g6, g7
from offcal.tictactoe import tictactoe_mdp

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
EXTENSION = (0.95, 0.99)  # added only to a family that falls short (preregistration §3)
N_VALUES, R, DRAWS = 4, 1000, 50
LOW, MINIMUM = 10.0, 2000
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "heldout_coverage.json"


def coverage_row(mdp, eps_values, pi_ref=None):
    """C* at each eps; pi_ref is the family's reference policy (G4 has its own, drawn
    independently of the transitions; every other family uses the softmax reference policy)."""
    if pi_ref is None:
        pi_ref, temperature = reference_policy(mdp)
    else:
        temperature = float("nan")
    pi_star = optimal_policy(mdp)
    return temperature, [cell_coverage(mdp, pi_ref, e, pi_star) for e in eps_values]


def low_count(cstar, datasets_per_draw):
    """Low-coverage datasets on the grid; cstar has shape (draws, eps)."""
    return int(N_VALUES * datasets_per_draw * (np.asarray(cstar) >= LOW).sum())


def main():
    eps_all = EPS_GRID + EXTENSION
    base = [eps_all.index(e) for e in EPS_GRID]
    specs = {
        "G1": ([tictactoe_mdp()], R),
        "G2": ([g2()], R),
        "G3": ([g3(i) for i in range(DRAWS)], R // DRAWS),
        "G4": ([(g4(i), g4_reference_policy(i)) for i in range(R)], 1),
        "G5": ([g5()], R),
        "G6": ([g6(i) for i in range(DRAWS)], R // DRAWS),
        "G7": ([g7()], R),
    }
    table = {"eps_grid": list(EPS_GRID), "extension": list(EXTENSION), "low": LOW,
             "minimum": MINIMUM, "families": {}}
    for name, (mdps, per_draw) in specs.items():
        rows = [coverage_row(m[0], eps_all, m[1]) if isinstance(m, tuple)
                else coverage_row(m, eps_all) for m in mdps]
        cstar = np.array([r for _, r in rows])
        count = low_count(cstar[:, base], per_draw)
        extended = count < MINIMUM
        if extended:
            count = low_count(cstar, per_draw)
        table["families"][name] = {
            "draws": len(mdps),
            "datasets_per_draw": per_draw,
            "temperature": [t for t, _ in rows],
            "cstar": cstar.tolist(),
            "extended": bool(extended),
            "low_coverage_datasets": count,
            "in_h1": count >= MINIMUM,
        }
    OUT.write_text(json.dumps(table) + "\n")

    order = np.argsort(eps_all)
    print("| Family | " + " | ".join(f"ε = {eps_all[i]}" for i in order)
          + " | low-coverage datasets |")
    print("|---|" + "---|" * (len(eps_all) + 1))
    for name, f in table["families"].items():
        c = np.array(f["cstar"])[:, order]
        cells = (np.median(c, 0) if len(c) > 1 else c[0])
        label = name if len(c) == 1 else f"{name}, median of {len(c)} draws"
        status = f"{f['low_coverage_datasets']:,}" + ("" if f["in_h1"] else " (dropped)")
        print(f"| {label} | " + " | ".join(f"{x:.1f}" for x in cells) + f" | {status} |")
        if len(c) > 1:
            print(f"| {name}, share with C* ≥ 10 | "
                  + " | ".join(f"{s:.2f}" for s in (c >= LOW).mean(0)) + " | |")


if __name__ == "__main__":
    main()
