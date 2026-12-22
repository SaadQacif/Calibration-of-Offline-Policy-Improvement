"""Exact coverage C* for every development family and behaviour mix (roadmap step 4).

Writes tests/fixtures/coverage_table.json (a regression fixture: tests recompute every number)
and prints a Markdown summary. C* depends only on the MDP and the behaviour policy, never on data
or on a certification method, so computing it before the freeze cannot bias any hypothesis.

Usage: python scripts/coverage_table.py
"""

import json
from pathlib import Path

import numpy as np

from offcal.coverage import cell_coverage, optimal_policy, reference_policy
from offcal.families import f1, f2, f3

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
F1_DRAWS = 50  # MDP draws per F1 cell; each draw serves R / F1_DRAWS datasets
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "coverage_table.json"


def coverage_row(mdp):
    pi_ref, temperature = reference_policy(mdp)
    pi_star = optimal_policy(mdp)
    return temperature, [cell_coverage(mdp, pi_ref, e, pi_star) for e in EPS_GRID]


def main():
    table = {"eps_grid": list(EPS_GRID), "families": {}}
    for name, mdp in (("F2", f2()), ("F3", f3())):
        t, row = coverage_row(mdp)
        table["families"][name] = {"temperature": t, "cstar": row}
    draws = [coverage_row(f1(seed)) for seed in range(F1_DRAWS)]
    table["families"]["F1"] = {"temperature": [t for t, _ in draws],
                               "cstar": [row for _, row in draws]}
    OUT.write_text(json.dumps(table, indent=1) + "\n")

    print("| Family | " + " | ".join(f"ε = {e}" for e in EPS_GRID) + " |")
    print("|---|" + "---|" * len(EPS_GRID))
    for name in ("F2", "F3"):
        row = table["families"][name]["cstar"]
        print(f"| {name} | " + " | ".join(f"{c:.1f}" for c in row) + " |")
    f1_rows = np.array(table["families"]["F1"]["cstar"])
    print("| F1 median | " + " | ".join(f"{c:.1f}" for c in np.median(f1_rows, 0)) + " |")
    print("| F1 share with C* ≥ 10 | " + " | ".join(f"{s:.2f}" for s in (f1_rows >= 10).mean(0))
          + " |")


if __name__ == "__main__":
    main()
