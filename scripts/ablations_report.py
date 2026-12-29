"""Tables of the ablations of preregistration §6 on the development families (docs/extensions.md).

Each ablation has R = 200 datasets per cell, every fifth replicate of the main study. For data
reuse, prior strength and reward noise the datasets (states and actions) are the main study's, so
each ablation is compared with the main study on the same datasets, and the discordant counts say
in how many datasets the ablation misses where the main study does not, and the reverse. The
discount ablations draw new datasets (the behaviour policies change with the discount), so they
are compared with the main study's same replicates only as two samples.

All rates are at delta = 0.05 with Wilson 95% intervals; failures count as no claim (§8), and the
table is repeated with failures counted as misses when any part has failures.

Usage: python scripts/ablations_report.py
"""

import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_report import LABEL, load  # noqa: E402

from offcal.runner import summarise  # noqa: E402

RAW = Path("results/raw")
METHODS = {
    "reuse": ("hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
              "ensemble_shared", "ensemble_independent", "robust_model"),
    "alpha0.1": ("posterior",), "alpha10": ("posterior",),
    "gamma0.8": ("hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
                 "ensemble_shared", "ensemble_independent", "robust_model", "spibb"),
    "noise": ("hcope_t", "hcope_eb", "wis_bootstrap"),
}
METHODS["gamma0.95"] = METHODS["gamma0.8"]
PAIRED = ("reuse", "alpha0.1", "alpha10", "noise")
# the prior-strength ablation's rows name the method with its prior
RENAMED = {"alpha0.1": {"posterior": "posterior_a0.1"}, "alpha10": {"posterior": "posterior_a10"}}
TITLE = {"reuse": "Data reuse (no split)", "alpha0.1": "Prior strength alpha0 = 0.1",
         "alpha10": "Prior strength alpha0 = 10", "gamma0.8": "Discount 0.8",
         "gamma0.95": "Discount 0.95", "noise": "Reward noise, sd 0.1 x reward range"}


def finished(pattern):
    paths = sorted(glob.glob(str(RAW / pattern)))
    return [p for p in paths if Path(p).with_suffix(".done").exists()]


def main_study():
    paths = [p for p in [str(RAW / "dev_F1.csv"), str(RAW / "dev_F3.csv")] if Path(p).exists()]
    rows = load(paths + finished("dev_F2_e*.csv"))
    return [r for r in rows if int(r["replicate"]) % 5 == 0]


def rate(s):
    return f"{s['bmr']:.3f} [{s['bmr_lo']:.3f}, {s['bmr_hi']:.3f}]"


def key(r):
    return (r["family"], r["eps"], r["n"], int(r["replicate"]), r["method"])


def miss(r):
    return (not r["failed"]) and r["lb_0.05"] > r["delta_true"]


def main():
    base = main_study()
    by_base = {key(r): r for r in base}
    for name, methods in METHODS.items():
        abl = load(finished(f"abl_{name}_*.csv"))
        if not abl:
            continue
        fams = sorted({r["family"] for r in abl})
        print(f"\n## {TITLE[name]}\n")
        head = "| Method | " + " | ".join(f"{f}: main study | {f}: ablation" for f in fams) + " |"
        print(head + "\n|---|" + "---|---|" * len(fams))
        for m in methods:
            cells = []
            for f in fams:
                b = [r for r in base if r["family"] == f and r["method"] == m]
                am = RENAMED.get(name, {}).get(m, m)
                a = [r for r in abl if r["family"] == f and r["method"] == am]
                if not a or not b:
                    cells.append("-- | --")
                    continue
                (sb,) = summarise(b, keys=("method",))
                (sa,) = summarise(a, keys=("method",))
                cells.append(f"{rate(sb)} | {rate(sa)}")
            print(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        if name in PAIRED:
            print("\nSame datasets: misses in the ablation only / in the main study only, "
                  "and certification rate main study -> ablation.\n")
            print("| Method | " + " | ".join(fams) + " |\n|---|" + "---|" * len(fams))
            for m in methods:
                cells = []
                for f in fams:
                    am = RENAMED.get(name, {}).get(m, m)
                    a = [r for r in abl if r["family"] == f and r["method"] == am]
                    pairs = [(r, by_base.get(key(r)[:4] + (m,))) for r in a]
                    pairs = [(x, y) for x, y in pairs if y is not None]
                    if not pairs:
                        cells.append("--")
                        continue
                    only_a = sum(miss(x) and not miss(y) for x, y in pairs)
                    only_b = sum(miss(y) and not miss(x) for x, y in pairs)
                    ca = sum((not x["failed"]) and x["lb_0.05"] > 0 for x, _ in pairs) / len(pairs)
                    cb = sum((not y["failed"]) and y["lb_0.05"] > 0 for _, y in pairs) / len(pairs)
                    cells.append(f"{only_a} / {only_b}; {cb:.3f} -> {ca:.3f}")
                print(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        failed = sum(r["failed"] for r in abl)
        n_sets = len({(r["family"], r["eps"], r["n"], r["replicate"]) for r in abl})
        print(f"\nDatasets: {n_sets}; failed rows: {failed}.")


if __name__ == "__main__":
    main()
