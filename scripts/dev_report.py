"""Tables of the development study (docs/development_study.md) from its CSV files.

Usage: python scripts/dev_report.py results/raw/dev_F1.csv results/raw/dev_F2.csv ...
"""

import csv
import sys

import numpy as np

from offcal.runner import summarise, wilson

NUM = ("eps", "n", "replicate", "draw", "cstar", "c_candidate", "delta_true", "value_range",
       "seconds", "rho_delta_true", "lb_0.01", "lb_0.05", "lb_0.1", "lb_0.2")
ORDER = ("hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
         "ensemble_independent", "ensemble_shared", "robust_model", "spibb")
LABEL = {"hcope_t": "HCOPE t", "hcope_eb": "HCOPE EB", "wis_bootstrap": "WIS boot",
         "model_bootstrap": "Model boot", "posterior": "Posterior",
         "ensemble_independent": "Ens. indep.", "ensemble_shared": "Ens. shared",
         "robust_model": "Robust model", "spibb": "SPIBB"}


def load(paths):
    rows = []
    for path in paths:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                for k in NUM:
                    if r.get(k) not in (None, ""):
                        r[k] = float(r[k])
                r["failed"] = r.get("failed") == "True"
                rows.append(r)
    return rows


def main():
    rows = load(sys.argv[1:])
    fams = sorted({r["family"] for r in rows})
    print("## Pooled by family at delta = 0.05 (Wilson 95% intervals)\n")
    print("| Method | " + " | ".join(f"{f} BMR | {f} certified" for f in fams) + " |")
    print("|---|" + "---|---|" * len(fams))
    for m in ORDER:
        cells = []
        for f in fams:
            (s,) = summarise(rows, keys=("method",),
                             where=lambda r, f=f, m=m: r["family"] == f and r["method"] == m)
            cells.append(f"{s['bmr']:.3f} [{s['bmr_lo']:.3f}, {s['bmr_hi']:.3f}] | "
                         f"{s['certified']:.3f}")
        print(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    print("\n## Bound-miss rate per cell at delta = 0.05\n")
    print("| Family | n | ε | C* | " + " | ".join(LABEL[m] for m in ORDER) + " |")
    print("|---|---|---|---|" + "---|" * len(ORDER))
    per = {(s["family"], s["n"], s["eps"], s["method"]): s
           for s in summarise(rows, keys=("family", "n", "eps", "method"))}
    for f in fams:
        for n in sorted({k[1] for k in per if k[0] == f}):
            for e in sorted({k[2] for k in per if k[0] == f and k[1] == n}):
                c = per[(f, n, e, ORDER[0])]["cstar"]
                vals = " | ".join(f"{per[(f, n, e, m)]['bmr']:.3f}" for m in ORDER)
                print(f"| {f} | {int(n)} | {e:g} | {c:.1f} | {vals} |")
    print("\n## Failures and the sensitivity reading of §8\n")
    fails = {m: sum(r["failed"] for r in rows if r["method"] == m) for m in ORDER}
    print(", ".join(f"{LABEL[m]}: {k}" for m, k in fails.items()))
    print("\n## SPIBB's own policy\n")
    sp = [r for r in rows if r["method"] == "spibb"]
    for f in fams:
        rs = [r for r in sp if r["family"] == f]
        worse = sum(r["delta_true"] < 0 for r in rs)
        lo, hi = wilson(worse, len(rs))
        print(f"{f}: J(pi) < J(pi_b) in {worse} of {len(rs)} datasets [{lo:.4f}, {hi:.4f}]; "
              f"mean J(pi) - J(pi_b) = {np.mean([r['delta_true'] for r in rs]):.4f}; "
              f"certified {sum(r['lb_0.05'] > 0 for r in rs)}")


if __name__ == "__main__":
    main()
