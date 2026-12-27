"""Figures of the development study (docs/development_study.md) from its CSV files.

Writes SVG files to docs/figures/. The files carry no date and a fixed id salt, so the same rows
give byte-identical figures (their hashes are listed in results/MANIFEST.sha256).

Usage: python scripts/figures.py results/raw/dev_F1.csv results/raw/dev_F2_e*.csv ...
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_report import LABEL, load  # noqa: E402

from offcal.predictions import cell_summary, cells  # noqa: E402
from offcal.runner import DELTAS, summarise, wilson  # noqa: E402

OUT = Path("docs/figures")
TRACK_A = ("hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
           "ensemble_independent", "ensemble_shared", "robust_model")
STYLE = {"hcope_t": ("#7f7f7f", "v"), "hcope_eb": ("#bcbcbc", "^"),
         "wis_bootstrap": ("#8c564b", "D"), "model_bootstrap": ("#1f77b4", "o"),
         "posterior": ("#2ca02c", "s"), "ensemble_independent": ("#ff7f0e", "P"),
         "ensemble_shared": ("#d62728", "X"), "robust_model": ("#9467bd", "*")}
FAMILY_COLOUR = {"F1": "#1f77b4", "F2": "#2ca02c", "F3": "#d62728"}


def setup():
    plt.rcParams.update({"svg.hashsalt": "offcal", "font.family": "DejaVu Sans",
                         "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 100})


PAPER = Path("paper/figures")


def save(fig, name):
    """SVG for the docs and PDF for the paper, both without dates so reruns are identical."""
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, metadata={"Date": None}, bbox_inches="tight")
    fig.savefig(PAPER / name.replace(".svg", ".pdf"),
                metadata={"CreationDate": None, "ModDate": None}, bbox_inches="tight")
    plt.close(fig)


def calibration(rows):
    fams = sorted({r["family"] for r in rows})
    fig, axes = plt.subplots(1, len(fams), figsize=(3.2 * len(fams), 3.0), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), fams, strict=True):
        ax.plot([0, 0.2], [0, 0.2], color="black", lw=0.8, ls="--", label="miss rate = δ")
        for m in TRACK_A:
            rs = [r for r in rows if r["family"] == f and r["method"] == m]
            y, lo, hi = [], [], []
            for d in DELTAS:
                (s,) = summarise(rs, delta=d, keys=("method",))
                y.append(s["bmr"])
                lo.append(s["bmr"] - s["bmr_lo"])
                hi.append(s["bmr_hi"] - s["bmr"])
            c, mk = STYLE[m]
            ax.errorbar(DELTAS, y, yerr=[lo, hi], color=c, marker=mk, ms=4, lw=1,
                        capsize=2, label=LABEL[m])
        ax.set_title(f"{f}, pooled over its cells")
        ax.set_xlabel("nominal δ")
        ax.set_xticks(DELTAS)
    np.atleast_1d(axes)[0].set_ylabel("bound-miss rate")
    np.atleast_1d(axes)[-1].legend(fontsize=7, frameon=False, loc="upper left",
                                   bbox_to_anchor=(1.0, 1.0))
    save(fig, "calibration.svg")


def miss_vs_coverage(rows):
    methods = ("model_bootstrap", "ensemble_independent", "posterior", "robust_model")
    per = summarise([r for r in rows if r["method"] in methods],
                    keys=("family", "n", "eps", "method"))
    fig, axes = plt.subplots(1, len(methods), figsize=(3.0 * len(methods), 2.8), sharey=True)
    for ax, m in zip(axes, methods, strict=True):
        for f, c in FAMILY_COLOUR.items():
            ss = [s for s in per if s["method"] == m and s["family"] == f]
            if not ss:
                continue
            ns = sorted({s["n"] for s in ss})
            for n in ns:
                pts = sorted((s["cstar"], s["bmr"]) for s in ss if s["n"] == n)
                x, y = zip(*pts, strict=True)
                ax.plot(x, y, color=c, lw=0.6 + 0.5 * ns.index(n), marker="o", ms=2.5,
                        alpha=0.85, label=f if n == ns[-1] else None)
        ax.axhline(0.05, color="black", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_title(LABEL[m])
        ax.set_xlabel("coverage C*")
    axes[0].set_ylabel("bound-miss rate at δ = 0.05")
    axes[-1].legend(frameon=False, fontsize=7, title="line width grows with n",
                    title_fontsize=7)
    save(fig, "miss_vs_coverage.svg")


def t2(rows):
    summaries = {c: cell_summary(rs) for c, rs in cells(rows, "ensemble_independent").items()}
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    top = 0.0
    for (f, _n, _e), s in sorted(summaries.items()):
        lo, hi = wilson(s["misses"], s["datasets"])
        hollow = s["support_missed"] > 0.1
        ax.errorbar(s["predicted"], s["bmr"], yerr=[[s["bmr"] - lo], [hi - s["bmr"]]],
                    fmt="o", ms=4, color=FAMILY_COLOUR[f], mfc="white" if hollow else None,
                    lw=0.8, capsize=1.5)
        top = max(top, hi, s["predicted"])
    ax.plot([0, top], [0, top], color="black", lw=0.8, ls="--")
    for f, c in FAMILY_COLOUR.items():
        ax.plot([], [], "o", color=c, label=f)
    ax.plot([], [], "o", color="grey", mfc="white", label="support missed > 10%")
    ax.legend(frameon=False, fontsize=7)
    ax.set_xlabel("Proposition 4 at the cell's κ and λ")
    ax.set_ylabel("observed miss rate, independent ensemble")
    save(fig, "t2_prediction.svg")


def main():
    setup()
    rows = load(sys.argv[1:])
    calibration(rows)
    miss_vs_coverage(rows)
    t2(rows)


if __name__ == "__main__":
    main()
