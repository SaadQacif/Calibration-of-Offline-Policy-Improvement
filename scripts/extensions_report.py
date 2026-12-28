"""Tables of the exploratory extensions (preregistration §5a; docs/extensions.md).

Method 11 is compared with method 10 under the shared candidate and the split, method 12 with the
independent-target ensemble it calibrates (on the same datasets: replicates 0 to 199 of each
cell), and on L1 every method is reported as in the development study.

Usage: python scripts/extensions_report.py
"""

import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_report import LABEL, load  # noqa: E402

from offcal.runner import summarise  # noqa: E402

RAW = Path("results/raw")
LABEL = dict(LABEL, robust_uniform="Uniform robust (11)",
             ensemble_calibrated="Calibrated ens. (12)", fqe_bootstrap="Bootstrapped FQE (13)")


def finished(pattern):
    single = ("dev_F1.csv", "dev_F3.csv")  # written in one piece, without a .done marker
    return [p for p in sorted(glob.glob(str(RAW / pattern)))
            if Path(p).with_suffix(".done").exists() or Path(p).name in single]


def line(label, rs):
    (s,) = summarise(rs, keys=("method",))
    cert = [r for r in rs if r["lb_0.05"] > 0]
    worse = sum(r["delta_true"] < 0 for r in rs) / len(rs)
    tight = f"{np.mean([r['delta_true'] - r['lb_0.05'] for r in cert]):.3f}" if cert else "--"
    return (f"| {label} | {s['bmr']:.3f} [{s['bmr_lo']:.3f}, {s['bmr_hi']:.3f}] | "
            f"{s['certified']:.3f} | {np.mean([r['delta_true'] for r in rs]):.3f} | "
            f"{worse:.3f} | {tight} |")


HEAD = ("| Method | miss rate at 0.05 | certified | mean true improvement | share worse than "
        "behaviour | mean slack when certified |\n|---|---|---|---|---|---|")


def main():
    dev = load(finished("dev_F1.csv") + finished("dev_F3.csv") + finished("dev_F2_e*.csv"))
    ext11 = load(finished("ext_robust_uniform_*.csv"))
    if ext11:
        print("## Method 11 against method 10\n")
        for f in sorted({r["family"] for r in ext11}):
            print(f"\n**{f}**\n\n{HEAD}")
            print(line(LABEL["robust_model"] + " (10), split candidate",
                       [r for r in dev if r["family"] == f and r["method"] == "robust_model"]))
            print(line(LABEL["robust_uniform"], [r for r in ext11 if r["family"] == f]))
    ext12 = load(finished("ext_ensemble_calibrated_*.csv"))
    if ext12:
        print("\n## Method 12 against the ensemble it calibrates (the same 200 datasets per cell, "
              "every fifth replicate of the study)\n")
        lin = load(finished("dev_L1_e*.csv"))
        for f in sorted({r["family"] for r in ext12}):
            base = [r for r in (lin if f == "L1" else dev) if r["family"] == f
                    and r["method"] == "ensemble_independent" and r["replicate"] % 5 == 0]
            mine = [r for r in ext12 if r["family"] == f]
            print(f"\n**{f}**\n\n{HEAD}")
            print(line(LABEL["ensemble_independent"], base))
            print(line(LABEL["ensemble_calibrated"], mine))
            cells = summarise(mine, keys=("eps", "n"))
            above = sum(c["bmr_lo"] > 0.05 for c in cells)
            print(f"\nCells with Wilson lower bound above 0.05: {above} of {len(cells)}; "
                  f"for the uncalibrated ensemble on the same datasets: "
                  f"{sum(c['bmr_lo'] > 0.05 for c in summarise(base, keys=('eps', 'n')))}.")
    lin = load(finished("dev_L1_e*.csv"))
    if len({r["eps"] for r in lin}) == 6:
        print(f"\n## Linear family L1\n\n{HEAD}")
        for m in ("hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
                  "ensemble_independent", "ensemble_shared", "robust_model", "fqe_bootstrap",
                  "spibb", "robust_uniform"):
            rs = [r for r in lin if r["method"] == m]
            if rs:
                print(line(LABEL[m], rs))
        print("\nPer cell, miss rate at 0.05:\n")
        ms = ("model_bootstrap", "posterior", "ensemble_independent", "fqe_bootstrap")
        print("| n | ε | " + " | ".join(LABEL[m] for m in ms) + " |")
        print("|---|---|" + "---|" * len(ms))
        per = {(s["n"], s["eps"], s["method"]): s
               for s in summarise([r for r in lin if r["method"] in ms],
                                  keys=("n", "eps", "method"))}
        for n in sorted({k[0] for k in per}):
            for e in sorted({k[1] for k in per}):
                print(f"| {int(n)} | {e:g} | " + " | ".join(
                    f"{per[(n, e, m)]['bmr']:.3f}" for m in ms) + " |")


if __name__ == "__main__":
    main()
