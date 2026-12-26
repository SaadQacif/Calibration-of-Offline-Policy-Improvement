"""Tables for the pilot report (docs/pilot.md) from the CSV written by scripts/pilot.py.

Besides the preregistered false-improvement rate, it reports the bound-miss rate
Pr(L(D) > Delta): how often the stated lower bound lies above the true improvement. A level-delta
lower bound promises a miss rate of at most delta in every cell, whether or not the candidate
improves, and FIR can never exceed it (a false certification has L > 0 >= Delta).

Usage: python scripts/pilot_report.py results/raw/pilot.csv
"""

import csv
import sys
from collections import defaultdict

import numpy as np

from offcal.runner import DELTAS, wilson

METHODS = ["hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
           "ensemble_independent", "ensemble_shared"]
SHORT = {"hcope_t": "HCOPE t", "hcope_eb": "HCOPE EB", "wis_bootstrap": "WIS boot",
         "model_bootstrap": "Model boot", "posterior": "Posterior",
         "ensemble_independent": "Ens. indep.", "ensemble_shared": "Ens. shared"}


def load(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append({k: (v if k in ("family", "method") else float(v)) for k, v in r.items()})
    return rows


def table(header, lines):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for line in lines:
        print("| " + " | ".join(line) + " |")
    print()


def main(path):
    rows = load(path)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["family"], r["n"], r["eps"], r["method"])].append(r)
    keys = sorted({k[:3] for k in cells})
    reps = len(cells[keys[0] + ("posterior",)])
    print(f"{len(rows) // len(METHODS)} datasets, {reps} per cell\n")

    print("**Design: the true improvement of the shared candidate (method-independent)**\n")
    lines = []
    for f, n, e in keys:
        rs = cells[(f, n, e, "posterior")]
        d = np.array([r["delta_true"] / r["value_range"] for r in rs])
        lines.append([f, f"{int(n)}", f"{e:g}", f"{np.median([r['cstar'] for r in rs]):.1f}",
                      f"{np.mean(d <= 1e-9):.3f}", f"{d.mean():.2f}", f"{d.min():.2f}"])
    table(["Family", "n", "ε", "C*", "Pr(Δ ≤ 0)", "mean Δ / range", "min Δ / range"], lines)

    for title, stat in (
        ("Bound-miss rate Pr(L > Δ) at δ = 0.05", lambda rs: np.mean(
            [r["lb_0.05"] > r["delta_true"] for r in rs])),
        ("Certification rate Pr(L > 0) at δ = 0.05", lambda rs: np.mean(
            [r["lb_0.05"] > 0 for r in rs])),
    ):
        print(f"**{title}**\n")
        lines = [[f, f"{int(n)}", f"{e:g}"] + [f"{stat(cells[(f, n, e, m)]):.3f}"
                                               for m in METHODS] for f, n, e in keys]
        table(["Family", "n", "ε"] + [SHORT[m] for m in METHODS], lines)

    print("**Miss rate pooled over all cells, by nominal δ (Wilson 95% interval)**\n")
    lines = []
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        out = []
        for d in DELTAS:
            k = sum(r[f"lb_{d:g}"] > r["delta_true"] for r in rs)
            lo, hi = wilson(k, len(rs))
            out.append(f"{k / len(rs):.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append([SHORT[m]] + out)
    table(["Method"] + [f"δ = {d:g}" for d in DELTAS], lines)

    print("**Worst cell per method at δ = 0.05 (miss rate, Wilson interval)**\n")
    lines = []
    for m in METHODS:
        worst = max(keys, key=lambda k, m=m: np.mean(
            [r["lb_0.05"] > r["delta_true"] for r in cells[k + (m,)]]))
        rs = cells[worst + (m,)]
        k = sum(r["lb_0.05"] > r["delta_true"] for r in rs)
        lo, hi = wilson(k, len(rs))
        lines.append([SHORT[m], f"{worst[0]}, n = {int(worst[1])}, ε = {worst[2]:g}",
                      f"{k / len(rs):.3f} [{lo:.3f}, {hi:.3f}]"])
    table(["Method", "Cell", "Miss rate"], lines)

    print("**Slack E[(Δ − L) / range] at δ = 0.05, and mean run time per dataset**\n")
    lines = []
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m and np.isfinite(r["lb_0.05"])]
        allr = [r for r in rows if r["method"] == m]
        slack = np.mean([(r["delta_true"] - r["lb_0.05"]) / r["value_range"] for r in rs])
        lines.append([SHORT[m], f"{slack:.2f}", f"{len(rs) / len(allr):.3f}",
                      f"{1000 * np.mean([r['seconds'] for r in allr]):.1f} ms"])
    table(["Method", "Slack", "Share finite", "Time"], lines)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/raw/pilot.csv")
