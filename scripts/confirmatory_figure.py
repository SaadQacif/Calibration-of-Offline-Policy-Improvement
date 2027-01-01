"""Figure of the confirmatory study's four decisions (docs/confirmatory_study.md).

Reads the confirmatory result files and writes docs/figures/confirmatory.svg and
paper/figures/confirmatory.pdf, without dates, so that the same rows give identical files. The
rates and intervals are those of scripts/confirmatory_report.py: failures count as no claim, and
the intervals are Clopper-Pearson at 95%.

Usage: python scripts/confirmatory_figure.py results/raw
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import beta  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import save, setup  # noqa: E402

from offcal import confirmatory as cf  # noqa: E402

FAMILIES = ("G2", "G3", "G4", "G5", "G6")
POSTERIOR_ARMS = ("G4c0.1", "G4", "G4c10")


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def counts(raw: Path) -> tuple[Counter, Counter]:
    """Misses and datasets per (arm, method, low coverage) at delta = 0.05."""
    miss, total = Counter(), Counter()
    for arm in cf.ARMS:
        for e in range(len(cf.EPS_GRID)):
            with open(raw / f"conf_{arm}_e{e}.csv", newline="") as fh:
                for r in csv.DictReader(fh):
                    key = (arm, r["method"], float(r["cstar"]) >= cf.LOW_COVERAGE)
                    total[key] += 1
                    if r["failed"] != "True" and float(r["lb_0.05"]) > float(r["delta_true"]):
                        miss[key] += 1
    return miss, total


def rate(miss, total, arm, method, low=None):
    keys = [k for k in total if k[0] == arm and k[1] == method and (low is None or k[2] == low)]
    k, n = sum(miss[x] for x in keys), sum(total[x] for x in keys)
    lo, hi = clopper_pearson(k, n)
    return k / n, k / n - lo, hi - k / n


def main(raw: Path) -> None:
    miss, total = counts(raw)
    setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [5, 3]})
    for ax in (a, b):
        ax.axhline(0.05, color="black", lw=0.8, ls="--", label="nominal δ = 0.05")
        ax.axhline(0.10, color="black", lw=0.8, ls=":", label="tolerance 0.10")
    x = range(len(FAMILIES))
    ys = [rate(miss, total, f, "ensemble_independent", True) for f in FAMILIES]
    a.errorbar([i - 0.12 for i in x], [y[0] for y in ys], yerr=[[y[1] for y in ys],
               [y[2] for y in ys]], fmt="P", color="#ff7f0e", ms=5, capsize=2,
               label="ensemble, independent targets")
    cal = [FAMILIES.index(f) for f in cf.CALIBRATED_ARMS]
    ys = [rate(miss, total, f, cf.CALIBRATED, True) for f in cf.CALIBRATED_ARMS]
    a.errorbar([i + 0.12 for i in cal], [y[0] for y in ys], yerr=[[y[1] for y in ys],
               [y[2] for y in ys]], fmt="o", color="#1f77b4", ms=4, capsize=2,
               label="simulation-calibrated ensemble")
    a.set_xticks(list(x), FAMILIES)
    a.set_ylim(0, 0.12)
    a.set_ylabel("bound-miss rate, low coverage")
    a.set_title("Investigations I and I-b")
    a.legend(fontsize=7, frameon=False, loc="lower left")
    ys = [rate(miss, total, arm, "posterior") for arm in POSTERIOR_ARMS]
    b.axhspan(0.04, 0.06, color="#2ca02c", alpha=0.12, lw=0, label="equivalence margin")
    b.errorbar(range(3), [y[0] for y in ys], yerr=[[y[1] for y in ys], [y[2] for y in ys]],
               fmt="s", color="#2ca02c", ms=4, capsize=2)
    b.set_xticks(range(3), ["prior 10x\ntoo diffuse", "matched\nprior",
                            "prior 10x\ntoo concentrated"])
    b.set_ylim(0, 0.12)
    b.set_ylabel("bound-miss rate, all datasets")
    b.set_title("Investigation II, posterior bound")
    b.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "confirmatory.svg")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
