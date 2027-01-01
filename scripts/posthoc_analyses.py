"""Post hoc analyses of the confirmatory results (docs/posthoc_analyses.md).

None of these analyses is in PREREGISTRATION.md v1.0; all were specified after the confirmatory
results were seen, decide nothing, and are reported as post hoc. They read the same raw files as
scripts/confirmatory_report.py, with the same conventions (failures count as no claim, a dataset
does not improve when its true improvement is at most 1e-9 of the value range, power among
datasets whose improvement is at least a tenth of the value range):

1. a partial-conjunction reanalysis of Investigations I and I-b, valid under composite nulls in
   which the families' miss rates differ (docs/derivations.md, Section 8);
2. decision-level metrics for every arm and method: certification rate, false-certification rate
   Pr(L > 0, Delta <= 0), the share of certifications that are false Pr(Delta <= 0 | L > 0),
   expected loss from false certification E[max(-Delta, 0) 1{L > 0}] in units of the value range,
   and power, pooled and by coverage level and sample size;
3. miss rates at the four nominal levels (calibration), with a figure;
4. paired comparisons of methods on identical datasets (exact McNemar tests, Holm-adjusted);
5. heterogeneity of the ensemble's miss rate across the MDP draws of G3 and G6, with
   draw-clustered bootstrap intervals;
6. the ensemble's misses split by whether the certification half of the data missed a
   state-action pair that the candidate reaches.

It also writes paper/generated/posthoc.tex (number macros) and
paper/generated/posthoc_table.tex, so that no number in the paper's post hoc sections is typed by
hand.

Usage: python scripts/posthoc_analyses.py results/raw > results/posthoc.md
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binom  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirmatory_figure import clopper_pearson  # noqa: E402
from figures import save, setup  # noqa: E402

from offcal import confirmatory as cf  # noqa: E402

DELTAS = cf.DELTAS
TAU = 0.10
ALPHA = 0.05
FAMILIES = ("G2", "G3", "G4", "G5", "G6")
OUT = Path("paper/generated")
MAC: dict[str, str] = {}
TEX: list[str] = []
WORD = {"G2": "Gtwo", "G3": "Gthree", "G4": "Gfour", "G5": "Gfive", "G6": "Gsix"}


def sci(x: float) -> str:
    """LaTeX scientific notation with two significant digits."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10**e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.1f} \\times 10^{{{e}}}"


LABEL = {"hcope_eb": "HCOPE (EB)", "posterior": "posterior", "ensemble_shared": "ens. shared",
         "ensemble_independent": "ens. indep.", "robust_model": "robust model",
         "ensemble_calibrated": "calibrated ens."}


def load(raw: Path) -> dict:
    """Column arrays per (arm, method)."""
    cols: dict = defaultdict(lambda: defaultdict(list))
    for arm in cf.ARMS:
        for e in range(len(cf.EPS_GRID)):
            with open(raw / f"conf_{arm}_e{e}.csv", newline="") as fh:
                for r in csv.DictReader(fh):
                    c = cols[(arm, r["method"])]
                    bad = r["failed"] == "True"
                    c["draw"].append(int(r["draw"]))
                    c["n"].append(int(r["n"]))
                    c["eps"].append(float(r["eps"]))
                    c["replicate"].append(int(r["replicate"]))
                    c["low"].append(float(r["cstar"]) >= cf.LOW_COVERAGE)
                    c["delta"].append(float(r["delta_true"]))
                    c["vr"].append(float(r["value_range"]))
                    c["gap"].append(r["cert_misses_support"] == "True")
                    for d in DELTAS:
                        c[f"lb{d:g}"].append(-np.inf if bad else float(r[f"lb_{d:g}"]))
    return {k: {f: np.asarray(v) for f, v in c.items()} for k, c in cols.items()}


def fmt(k: int, n: int) -> str:
    lo, hi = clopper_pearson(k, n)
    return f"{k / n:.4f} [{lo:.4f}, {hi:.4f}]"


def p_below(k: int, n: int) -> float:
    """One-sided p-value for H0: mean miss probability >= TAU against < TAU. Valid for
    heterogeneous trials when k <= n TAU - 1 (Hoeffding 1956, Theorem 4); 1 otherwise."""
    return float(binom.cdf(k, n, TAU)) if k <= n * TAU - 1 else 1.0


def p_above(k: int, n: int) -> float:
    """One-sided p-value for H0: mean miss probability <= TAU against > TAU; valid when
    k >= n TAU + 1, 1 otherwise."""
    return float(binom.sf(k - 1, n, TAU)) if k >= n * TAU + 1 else 1.0


def partial_conjunction(ps: list[float], r: int) -> float:
    """Bonferroni partial-conjunction p-value for 'at least r of the nulls are false'
    (Benjamini and Heller, 2008): (m - r + 1) times the r-th smallest p-value, capped at 1."""
    m = len(ps)
    return min(1.0, (m - r + 1) * sorted(ps)[r - 1])


def section_partial_conjunction(data) -> None:
    print("## 1. Partial-conjunction reanalysis of Investigations I and I-b\n")
    print("Each family's null for the claim 'below' is that its mean miss probability at "
          "delta = 0.05 on low-coverage datasets is at least 0.10, and for 'above' that it is at "
          "most 0.10. The partial-conjunction p-value tests the claim that at least r of the m "
          "families are below (or above); it is valid whatever the families' true rates are, "
          "including mixtures of rates on both sides of 0.10 (docs/derivations.md, Section 8).\n")
    for title, method, fams, r, word in (
            ("I, method 7", "ensemble_independent", FAMILIES, 3, "'rejected'"),
            ("I-b, method 12", cf.CALIBRATED, cf.CALIBRATED_ARMS, 2, "'supported'")):
        print(f"### {title}: at least {r} of {len(fams)}\n")
        print("| Family | misses | datasets | rate [95% CI] | p, below 0.10 | p, above 0.10 |")
        print("|---|---|---|---|---|---|")
        pb, pa = [], []
        for f in fams:
            c = data[(f, method)]
            low = c["low"]
            k = int((c["lb0.05"][low] > c["delta"][low]).sum())
            n = int(low.sum())
            pb.append(p_below(k, n))
            pa.append(p_above(k, n))
            print(f"| {f} | {k} | {n:,} | {fmt(k, n)} | {pb[-1]:.2e} | {pa[-1]:.2e} |")
        qb, qa = partial_conjunction(pb, r), partial_conjunction(pa, r)
        tag = "I" if r == 3 else "Ib"
        MAC[f"ph{tag}pc"] = sci(qb)
        MAC[f"ph{tag}worst"] = f"{1 - 0.975 ** (len(fams) - r + 1):.3f}"
        verdict = (f"at least {r} below, the same verdict as the preregistered {word}"
                   if qb <= ALPHA else f"at least {r} above" if qa <= ALPHA else "no verdict")
        print(f"\nPartial-conjunction p-value, at least {r} below: {qb:.2e}; at least {r} above: "
              f"{qa:.2e}. At level {ALPHA}: {verdict}.\n")


def decision_metrics(c, mask=None) -> dict:
    m = np.ones_like(c["delta"], dtype=bool) if mask is None else mask
    lb, d, vr = c["lb0.05"][m], c["delta"][m], c["vr"][m]
    cert = lb > 0
    nonimp = d <= 1e-9 * vr
    big = d >= 0.1 * vr
    out = {"n": int(m.sum()), "cert": int(cert.sum()), "fc": int((cert & nonimp).sum()),
           "nonimp": int(nonimp.sum()),
           "loss": float(np.sum(np.where(cert & nonimp, -d / vr, 0.0))) / max(int(m.sum()), 1),
           "big": int(big.sum()), "cert_big": int((cert & big).sum())}
    miss = lb > d
    out["miss"] = int(miss.sum())
    out["over"] = float(np.mean((lb[miss] - d[miss]) / vr[miss])) if miss.any() else float("nan")
    return out


def section_decision(data) -> None:
    print("## 2. Decision-level metrics at delta = 0.05\n")
    print("FCR is the false-certification rate Pr(L > 0, Delta <= 0); FDR is the share of "
          "certifications that are false, Pr(Delta <= 0 | L > 0), shown only when there are "
          "certifications; loss is E[max(-Delta, 0) 1{L > 0}] in units of the value range; "
          "non-improving is the share of datasets whose candidate does not improve; overstatement "
          "is the mean of L - Delta over the misses, in units of the value range, which measures "
          "by how much a missed bound overstates the improvement.\n")
    print("| Arm | Method | certified | non-improving | miss rate | FCR [95% CI] | FDR | loss | "
          "overstatement | power |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in cf.ARMS:
        for method in cf.ALL_METHODS:
            if (arm, method) not in data:
                continue
            s = decision_metrics(data[(arm, method)])
            fdr = f"{s['fc'] / s['cert']:.4f}" if s["cert"] else "--"
            if arm == "G5" and method in ("ensemble_shared", "ensemble_independent", "posterior"):
                key = {"ensemble_shared": "Shared", "ensemble_independent": "Indep",
                       "posterior": "Post"}[method]
                MAC[f"phfcr{key}Gfive"] = f"{s['fc'] / s['n']:.4f}"
                MAC[f"phfdr{key}Gfive"] = f"{s['fc'] / max(s['cert'], 1):.4f}"
                MAC["phnonimpGfive"] = f"{s['nonimp'] / s['n']:.3f}"
            if arm in FAMILIES and method in ("ensemble_independent", "posterior",
                                              "ensemble_shared"):
                power = f"{s['cert_big'] / s['big']:.3f}" if s["big"] else "--"
                TEX.append(f"{arm} & {LABEL[method]} & {s['miss'] / s['n']:.4f} & "
                           f"{s['fc'] / s['n']:.4f} & {s['over']:.4f} & {power} \\\\")
            power = f"{s['cert_big'] / s['big']:.3f}" if s["big"] else "--"
            over = f"{s['over']:.4f}" if s["miss"] else "--"
            print(f"| {arm} | {method} | {s['cert'] / s['n']:.3f} | {s['nonimp'] / s['n']:.3f} | "
                  f"{s['miss'] / s['n']:.4f} | {fmt(s['fc'], s['n'])} | {fdr} | {s['loss']:.2e} | "
                  f"{over} | {power} |")
    print("\n### By coverage level and sample size, ensemble with independent targets and "
          "posterior bound\n")
    print("| Arm | Method | coverage | n | datasets | miss rate | FCR | certified | power |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in FAMILIES:
        for method in ("ensemble_independent", "posterior"):
            c = data[(arm, method)]
            for low in (True, False):
                for n in cf.N_GRID:
                    m = (c["low"] == low) & (c["n"] == n)
                    if not m.any():
                        continue
                    s = decision_metrics(c, m)
                    miss = int((c["lb0.05"][m] > c["delta"][m]).sum())
                    power = f"{s['cert_big'] / s['big']:.3f}" if s["big"] else "--"
                    print(f"| {arm} | {method} | {'low' if low else 'adequate'} | {n} | "
                          f"{s['n']:,} | {miss / s['n']:.4f} | {s['fc'] / s['n']:.4f} | "
                          f"{s['cert'] / s['n']:.3f} | {power} |")
    print()


def section_calibration(data) -> None:
    print("## 3. Miss rate at the four nominal levels\n")
    print("| Arm | Method | " + " | ".join(f"delta = {d:g}" for d in DELTAS) + " |")
    print("|---|---|" + "---|" * len(DELTAS))
    for arm in cf.ARMS:
        for method in cf.ALL_METHODS:
            if (arm, method) not in data:
                continue
            c = data[(arm, method)]
            cells = [f"{np.mean(c[f'lb{d:g}'] > c['delta']):.4f}" for d in DELTAS]
            print(f"| {arm} | {method} | " + " | ".join(cells) + " |")
    print()
    setup()
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(12, 2.8), sharey=True)
    for ax, f in zip(axes, FAMILIES, strict=True):
        ax.plot([0, 0.2], [0, 0.2], color="black", lw=0.8, ls="--")
        for method in cf.ALL_METHODS:
            if (f, method) not in data:
                continue
            c = data[(f, method)]
            ax.plot(DELTAS, [np.mean(c[f"lb{d:g}"] > c["delta"]) for d in DELTAS], marker="o",
                    ms=3, lw=1, label=LABEL[method])
        ax.set_title(f)
        ax.set_xlabel("nominal δ")
        ax.set_xticks([0.05, 0.10, 0.20])
    axes[0].set_ylabel("bound-miss rate")
    axes[-1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "confirmatory_calibration.svg")


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * float(binom.cdf(min(n01, n10), n, 0.5)))
    return n10, n01, p


def section_paired(data) -> None:
    print("## 4. Paired comparisons of miss indicators on identical datasets\n")
    print("Exact McNemar tests at delta = 0.05; 'a only' counts datasets where the first method "
          "missed and the second did not. p-values are Holm-adjusted over the whole table.\n")
    rows = []
    pairs = [("ensemble_independent", "ensemble_shared"), ("ensemble_independent", "posterior"),
             ("posterior", "robust_model")]
    for arm in cf.ARMS:
        for a, b in pairs:
            ca, cb = data[(arm, a)], data[(arm, b)]
            ma, mb = ca["lb0.05"] > ca["delta"], cb["lb0.05"] > cb["delta"]
            rows.append((arm, a, b, "all", *mcnemar(ma, mb)))
    for arm in cf.CALIBRATED_ARMS:
        cc, ce = data[(arm, cf.CALIBRATED)], data[(arm, "ensemble_independent")]
        key = {(d, r, e, n): i for i, (d, r, e, n) in
               enumerate(zip(ce["draw"], ce["replicate"], ce["eps"], ce["n"], strict=True))}
        idx = np.array([key[(d, r, e, n)] for d, r, e, n in
                        zip(cc["draw"], cc["replicate"], cc["eps"], cc["n"], strict=True)])
        mc = cc["lb0.05"] > cc["delta"]
        me = ce["lb0.05"][idx] > ce["delta"][idx]
        rows.append((arm, "ensemble_independent", cf.CALIBRATED, "low coverage", *mcnemar(me, mc)))
    order = np.argsort([r[-1] for r in rows])
    m = len(rows)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i][-1]))
        adj[i] = running
    print("| Arm | a | b | datasets | a only | b only | Holm p |")
    print("|---|---|---|---|---|---|---|")
    for r, p in zip(rows, adj, strict=True):
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {p:.2e} |")
    print()


def section_heterogeneity(data, rng: np.random.Generator) -> None:
    print("## 5. Heterogeneity across MDP draws, ensemble with independent targets\n")
    print("Per-draw miss rates at delta = 0.05 over the 480 datasets of each draw (all coverage "
          "levels, so the pooled rates differ from the low-coverage rates of Investigation I), "
          "and "
          "a draw-clustered bootstrap interval (10,000 resamples of the 50 draws, seed 0) for "
          "the pooled rate.\n")
    print("| Arm | pooled rate | clustered 95% interval | draws | min | median | max | "
          "draws above 0.10 |")
    print("|---|---|---|---|---|---|---|---|")
    for arm in ("G3", "G6"):
        c = data[(arm, "ensemble_independent")]
        miss = c["lb0.05"] > c["delta"]
        draws = np.unique(c["draw"])
        k = np.array([miss[c["draw"] == d].sum() for d in draws], dtype=float)
        n = np.array([(c["draw"] == d).sum() for d in draws], dtype=float)
        rates = k / n
        boot = []
        for _ in range(10_000):
            i = rng.integers(0, len(draws), len(draws))
            boot.append(k[i].sum() / n[i].sum())
        lo, hi = np.quantile(boot, [0.025, 0.975])
        w = WORD[arm]
        MAC[f"phdrawmin{w}"], MAC[f"phdrawmax{w}"] = f"{rates.min():.3f}", f"{rates.max():.3f}"
        MAC[f"phdrawsabove{w}"] = str(int((rates > TAU).sum()))
        print(f"| {arm} | {k.sum() / n.sum():.4f} | [{lo:.4f}, {hi:.4f}] | {len(draws)} | "
              f"{rates.min():.4f} | {np.median(rates):.4f} | {rates.max():.4f} | "
              f"{int((rates > TAU).sum())} |")
    print()


def section_support(data) -> None:
    print("## 6. Ensemble misses and unseen support\n")
    print("Datasets split by whether the certification half missed a state-action pair that "
          "the candidate reaches, a case in which every bootstrap member shares the same gap.\n")
    print("| Arm | Method | datasets with gap | miss rate, gap | miss rate, no gap |")
    print("|---|---|---|---|---|")
    for arm in FAMILIES:
        for method in ("ensemble_independent", "ensemble_shared", "posterior"):
            c = data[(arm, method)]
            miss = c["lb0.05"] > c["delta"]
            g = c["gap"]
            a = f"{miss[g].mean():.4f}" if g.any() else "--"
            b = f"{miss[~g].mean():.4f}" if (~g).any() else "--"
            print(f"| {arm} | {method} | {int(g.sum()):,} | {a} | {b} |")
    print()


def overstatement_macros(data) -> None:
    for method, key in (("ensemble_independent", "Indep"), ("posterior", "Post"),
                        ("ensemble_shared", "Shared")):
        vals = []
        for f in FAMILIES:
            c = data[(f, method)]
            miss = c["lb0.05"] > c["delta"]
            vals.append(float(np.mean((c["lb0.05"][miss] - c["delta"][miss]) / c["vr"][miss])))
        MAC[f"phover{key}min"], MAC[f"phover{key}max"] = f"{min(vals):.4f}", f"{max(vals):.4f}"
    nonimp = [float(np.mean(data[(a, "hcope_eb")]["delta"]
                            <= 1e-9 * data[(a, "hcope_eb")]["vr"])) for a in cf.ARMS if a != "G5"]
    MAC["phnonimpothers"] = f"{max(nonimp):.3f}"


def write_tex() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "posthoc.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(MAC.items())))
    (OUT / "posthoc_table.tex").write_text("\n".join(TEX) + "\n\\bottomrule\n")


def main(raw: Path) -> None:
    data = load(raw)
    print("# Post hoc analyses of the confirmatory results\n")
    print("These analyses were specified after the confirmatory results were seen. They are "
          "not part of PREREGISTRATION.md v1.0, decide nothing, and are reported as post hoc; "
          "the preregistered decisions are in results/confirmatory.md.\n")
    section_partial_conjunction(data)
    section_decision(data)
    section_calibration(data)
    section_paired(data)
    section_heterogeneity(data, np.random.default_rng(0))
    section_support(data)
    overstatement_macros(data)
    write_tex()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
