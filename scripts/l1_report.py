"""Tables of the linear family L1 (docs/linear_family.md) from its CSV files.

L1 is the development family of preregistration §5a: every Track A method of the main study,
bootstrapped linear fitted-Q evaluation (method 13) and the two methods that choose their own
policy, SPIBB (method 9) and the uniform robust certificate (method 11).

Usage: python scripts/l1_report.py results/raw/dev_L1_e0.csv ... results/raw/dev_L1_e5.csv
"""

import sys

import numpy as np

from offcal.runner import summarise, wilson

sys.path.insert(0, "scripts")
from dev_report import LABEL, load  # noqa: E402

TRACK_A = ("hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
           "ensemble_independent", "ensemble_shared", "robust_model", "fqe_bootstrap")
OWN = ("spibb", "robust_uniform")
ORDER = TRACK_A + OWN
LABEL = dict(LABEL, fqe_bootstrap="Linear FQE", robust_uniform="Robust uniform")


def row(s):
    return (f"{s['bmr']:.3f} [{s['bmr_lo']:.3f}, {s['bmr_hi']:.3f}] | {s['certified']:.3f} | "
            f"{s['power']:.3f}")


def main():
    rows = [r for r in load(sys.argv[1:]) if r["family"] == "L1"]
    n_data = len({(r["eps"], r["n"], r["replicate"]) for r in rows})
    print(f"{n_data} datasets, {len(rows)} rows.\n")
    print("## Pooled at delta = 0.05 (Wilson 95% intervals)\n")
    print("| Method | BMR | certified | power | cells with BMR above 0.05 | failed |")
    print("|---|---|---|---|---|---|")
    cells = {(s["method"], s["eps"], s["n"]): s
             for s in summarise(rows, keys=("method", "eps", "n"))}
    for m in ORDER:
        (s,) = summarise(rows, keys=("method",), where=lambda r, m=m: r["method"] == m)
        above = sum(c["bmr_lo"] > 0.05 for k, c in cells.items() if k[0] == m)
        total = sum(1 for k in cells if k[0] == m)
        print(f"| {LABEL[m]} | {row(s)} | {above} of {total} | {s['failed']} |")

    print("\n## Bound-miss rate per cell at delta = 0.05\n")
    print("| n | ε | C* | " + " | ".join(LABEL[m] for m in ORDER) + " |")
    print("|---|---|---|" + "---|" * len(ORDER))
    for n in sorted({k[2] for k in cells}):
        for e in sorted({k[1] for k in cells}):
            c = cells[(ORDER[0], e, n)]["cstar"]
            vals = " | ".join(f"{cells[(m, e, n)]['bmr']:.3f}" for m in ORDER)
            print(f"| {int(n)} | {e:g} | {c:.1f} | {vals} |")

    print("\n## By sample size, pooled over ε\n")
    print("| Method | " + " | ".join(f"n = {int(n)}" for n in sorted({k[2] for k in cells}))
          + " |")
    print("|---|" + "---|" * len({k[2] for k in cells}))
    by_n = {(s["method"], s["n"]): s for s in summarise(rows, keys=("method", "n"))}
    for m in ORDER:
        vals = " | ".join(f"{by_n[(m, n)]['bmr']:.3f} / {by_n[(m, n)]['certified']:.3f}"
                          for n in sorted({k[1] for k in by_n}))
        print(f"| {LABEL[m]} | {vals} |")
    print("\nEach entry is the miss rate / the share certified.")

    print("\n## Support of the certification split (Track A), by sample size\n")
    print("A dataset's split misses support when the candidate reaches a state-action pair that "
          "the certification half never logged. Coverage of the support grows with n, so the "
          "comparison is made within each n; a pooled comparison would mix the two.\n")
    ns = sorted({r["n"] for r in rows})
    print("| Method | " + " | ".join(f"n = {int(n)}, covered | n = {int(n)}, missed" for n in ns)
          + " |")
    print("|---|" + "---|---|" * len(ns))
    for m in TRACK_A:
        out = []
        for n in ns:
            for flag in ("False", "True"):
                rs = [r for r in rows if r["method"] == m and r["n"] == n
                      and r["cert_misses_support"] == flag]
                if rs:
                    (s,) = summarise(rs, keys=("method",))
                    out.append(f"{s['bmr']:.3f} ({len(rs)})")
                else:
                    out.append("--")
        print(f"| {LABEL[m]} | " + " | ".join(out) + " |")

    print("\n## Policies chosen by the methods themselves\n")
    shared = [r for r in rows if r["method"] == "hcope_t"]
    worse = sum(r["delta_true"] < 0 for r in shared)
    lo, hi = wilson(worse, len(shared))
    rel = np.mean([r["delta_true"] / r["value_range"] for r in shared])
    print(f"Shared candidate: J(pi) < J(pi_b) in {worse} of {len(shared)} [{lo:.4f}, {hi:.4f}]; "
          f"mean Delta / value range {rel:.4f}")
    for m in OWN:
        rs = [r for r in rows if r["method"] == m]
        worse = sum(r["delta_true"] < 0 for r in rs)
        lo, hi = wilson(worse, len(rs))
        cert = [r for r in rs if not r["failed"] and r["lb_0.05"] > 0]
        print(f"{LABEL[m]}: J(pi) < J(pi_b) in {worse} of {len(rs)} [{lo:.4f}, {hi:.4f}]; "
              f"mean Delta / value range "
              f"{np.mean([r['delta_true'] / r['value_range'] for r in rs]):.4f}; "
              f"certified {len(cert)}, mean Delta / value range of the certified "
              + (f"{np.mean([r['delta_true'] / r['value_range'] for r in cert]):.4f}" if cert
                 else "--"))

    print("\n## Calibration at every nominal level, pooled\n")
    print("| Method | " + " | ".join(f"δ = {d:g}" for d in (0.01, 0.05, 0.1, 0.2)) + " |")
    print("|---|---|---|---|---|")
    for m in ORDER:
        vals = []
        for d in (0.01, 0.05, 0.1, 0.2):
            (s,) = summarise(rows, delta=d, keys=("method",),
                             where=lambda r, m=m: r["method"] == m)
            vals.append(f"{s['bmr']:.3f}")
        print(f"| {LABEL[m]} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
