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


def retimed(rows, pattern):
    """Rows of a part with any datasets rerun to time them (``<part>.retimed.csv``) put in place:
    a dataset that went over the 60 s limit of preregistration §8 on the machine that ran it is
    rerun on the reference machine from the same seeds, and its bounds must agree."""
    out = list(rows)
    for path in sorted(glob.glob(str(RAW / pattern))):
        new = {(r["family"], r["eps"], r["n"], r["replicate"], r["method"]): r
               for r in load([path])}
        for i, r in enumerate(out):
            k = (r["family"], r["eps"], r["n"], r["replicate"], r["method"])
            if k in new:
                assert abs(new[k]["lb_0.05"] - r["lb_0.05"]) <= 1e-9 * r["value_range"]
                out[i] = new[k]
    return out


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
    ext12_raw = load(finished("ext_ensemble_calibrated_*.csv"))
    ext12 = retimed(ext12_raw, "ext_ensemble_calibrated_*.retimed.csv")
    if ext12:
        print("\n## Method 12 against the ensemble it calibrates (the same 200 datasets per cell, "
              "every fifth replicate of the study)\n")
        lin = load(finished("dev_L1_e*.csv"))
        for f in sorted({r["family"] for r in ext12}):
            base = [r for r in (lin if f == "L1" else dev) if r["family"] == f
                    and r["method"] == "ensemble_independent" and r["replicate"] % 5 == 0]
            eps = {r["eps"] for r in base}
            mine = [r for r in ext12 if r["family"] == f and r["eps"] in eps]
            raw = [r for r in ext12_raw if r["family"] == f and r["eps"] in eps]
            note = "" if len(eps) == 6 else f" (eps in {sorted(eps)}, where the study has run)"
            print(f"\n**{f}**{note}\n\n{HEAD}")
            print(line(LABEL["ensemble_independent"], base))
            print(line(LABEL["ensemble_calibrated"], mine))
            n_fail = sum(r["failed"] for r in raw)
            if n_fail:
                print(line(LABEL["ensemble_calibrated"] + ", time-outs as failures", raw))
                print(f"\n{n_fail} datasets went over the 60 s limit on the machine that ran "
                      "them and were rerun to time them; the second line counts them as no "
                      "claim. Counted as misses instead, the miss rate is "
                      f"{summarise(raw, keys=('method',), failures='claim')[0]['bmr']:.3f}.")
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
