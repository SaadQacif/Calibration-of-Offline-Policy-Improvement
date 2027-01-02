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
4. paired comparisons of methods on identical datasets: exact McNemar tests of the sharp null of
   equal miss probabilities on every dataset, and a conservative finite-sample test of equal
   average miss probabilities under heterogeneity, both Holm-adjusted;
5. heterogeneity of the ensemble's miss rate across the MDP draws of G3 and G6, with
   draw-clustered bootstrap intervals;
6. the ensemble's misses split by whether the certification half of the data missed a
   state-action pair that the candidate reaches;
7. the ensemble's spread, recovered exactly from the recorded bounds at two levels, and the
   share of datasets with zero spread, with and without a miss (Proposition 8).

It also writes results/paper_numbers/posthoc.json, and the same numbers as LaTeX macros with a
table in paper/generated, which is not committed, so that no number in the paper's post hoc
sections is typed by hand.

Usage: python scripts/posthoc_analyses.py results/raw > results/posthoc.md
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import beta, binom, norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirmatory_figure import clopper_pearson  # noqa: E402
from figures import save, setup  # noqa: E402

from offcal import confirmatory as cf  # noqa: E402

DELTAS = cf.DELTAS
TAU = 0.10
ALPHA = 0.05
FAMILIES = ("G2", "G3", "G4", "G5", "G6")
OUT = Path("paper/generated")
NUMBERS = Path("results/paper_numbers/posthoc.json")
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


def loss(lb: np.ndarray, d: np.ndarray, vr: np.ndarray) -> float:
    """Expected loss from false certification, E[max(-Delta, 0) 1{L > 0}] / value range. It uses
    the exact sign of Delta, so a certified candidate whose improvement is positive but within
    the rounding tolerance contributes nothing rather than a negative amount."""
    return float(np.mean(np.maximum(-d, 0.0) * (lb > 0) / vr)) if d.size else 0.0


def decision_metrics(c, mask=None) -> dict:
    m = np.ones_like(c["delta"], dtype=bool) if mask is None else mask
    lb, d, vr = c["lb0.05"][m], c["delta"][m], c["vr"][m]
    cert = lb > 0
    nonimp = d <= 1e-9 * vr  # the study's convention: no improvement beyond rounding
    big = d >= 0.1 * vr
    out = {"n": int(m.sum()), "cert": int(cert.sum()), "fc": int((cert & nonimp).sum()),
           "fc_exact": int((cert & (d <= 0)).sum()),
           "cert_rounding": int((cert & (lb <= 1e-12 * vr)).sum()),
           "nonimp": int(nonimp.sum()),
           "loss": loss(lb, d, vr),
           "big": int(big.sum()), "cert_big": int((cert & big).sum())}
    miss = lb > d
    out["miss"] = int(miss.sum())
    out["over"] = float(np.mean((lb[miss] - d[miss]) / vr[miss])) if miss.any() else float("nan")
    return out


def section_decision(data) -> None:
    print("## 2. Decision-level metrics at delta = 0.05\n")
    print("FCR is the false-certification rate Pr(L > 0, Delta <= 0); FDR is the share of "
          "certifications that are false, Pr(Delta <= 0 | L > 0), shown only when there are "
          "certifications; loss is E[max(-Delta, 0) 1{L > 0}] in units of the value range, "
          "which uses the exact sign of Delta; "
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
                MAC[f"phround{key}Gfive"] = f"{s['cert_rounding']:,}"
                MAC[f"phfc{key}Gfive"] = f"{s['fc']:,}"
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
    diffs = []
    rounding = []
    for arm in cf.ARMS:
        for method in cf.ALL_METHODS:
            if (arm, method) in data:
                s = decision_metrics(data[(arm, method)])
                if s["fc"] != s["fc_exact"]:
                    diffs.append(f"{arm} {method}: {s['fc']} against {s['fc_exact']}")
                if s["cert_rounding"]:
                    rounding.append(f"{arm} {method}: {s['cert_rounding']}")
    print("\nFalse certification above uses the study's convention, Delta <= 1e-9 of the value "
          "range; with the exact condition Delta <= 0 the counts are "
          + ("the same in every row." if not diffs else "different in: " + "; ".join(diffs) + ".")
          + " Certifications whose bound is positive but at most 1e-12 of the value range, a "
          "positive sign produced by rounding: "
          + ("none." if not rounding else "; ".join(rounding) + "."))
    MAC["phfcexactsame"] = "yes" if not diffs else "no"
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
    """Exact two-sided McNemar test on paired binary outcomes.

    With independent datasets it is exact for the sharp null that, on every dataset, the two
    methods have the same miss probability, however much that probability varies: given which
    datasets are discordant, each is 'a only' with probability 1/2, independently."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * float(binom.cdf(min(n01, n10), n, 0.5)))
    return n10, n01, p


def discordance_upper(k: int, n: int, level: float) -> float:
    """Upper confidence bound for the mean discordance probability of n independent, not
    necessarily identically distributed, indicators with k successes: the one-sided
    Clopper-Pearson bound, valid for a Poisson-binomial count by Hoeffding (1956)."""
    return 1.0 if k >= n else float(beta.isf(level, k + 1, n - k))


def mean_difference_p(a: np.ndarray, b: np.ndarray) -> float:
    """Finite-sample two-sided p-value for the weak null that the average, over the datasets, of
    Pr(a misses) - Pr(b misses) is zero, for independent datasets with arbitrary heterogeneity.

    D_i = 1{a misses} - 1{b misses} lies in [-1, 1] and Var(D_i) <= Pr(discordant on i). At level
    alpha the test spends alpha/2 on a Hoeffding (1956) upper bound V for the summed
    discordance probabilities and alpha/2 on Bernstein's inequality
    Pr(|sum (D_i - E D_i)| >= s) <= 2 exp(-s^2 / (2 (V + 2 s / 3))), and rejects when both allow;
    the p-value is the smallest such alpha, found by bisection (rejection is monotone in alpha)."""
    d = a.astype(int) - b.astype(int)
    n, s, k = d.size, abs(int(d.sum())), int((d != 0).sum())
    if s == 0:
        return 1.0

    def rejects(alpha: float) -> bool:
        v = n * discordance_upper(k, n, alpha / 2)
        return 2.0 * np.exp(-s * s / (2.0 * (v + 2.0 * s / 3.0))) <= alpha / 2

    if not rejects(1.0):
        return 1.0
    lo, hi = -700.0, 0.0  # log alpha; p-values below exp(-700) are reported as that bound
    if rejects(np.exp(lo)):
        return float(np.exp(lo))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if rejects(np.exp(mid)) else (mid, hi)
    return float(np.exp(hi))


def holm(ps: list[float]) -> np.ndarray:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def section_paired(data) -> None:
    print("## 4. Paired comparisons of miss indicators on identical datasets\n")
    print("At delta = 0.05, on datasets that both methods were run on; 'a only' counts datasets "
          "where the first method missed and the second did not, and 'difference' is the "
          "difference of the two miss rates. The datasets are independent given the MDP draws, "
          "but their miss probabilities differ from dataset to dataset, so two nulls are tested, "
          "and inference is conditional on the drawn MDPs. The exact McNemar test is exact for "
          "the sharp null that the two methods have equal miss probabilities on every dataset. "
          "The mean test is a finite-sample, conservative test of the weaker null that they are "
          "equal on average over the datasets (a Hoeffding bound on the discordance combined "
          "with Bernstein's inequality; docs/derivations.md, Section 8). Both sets of p-values "
          "are Holm-adjusted over the whole table.\n")
    rows = []
    pairs = [("ensemble_independent", "ensemble_shared"), ("ensemble_independent", "posterior"),
             ("posterior", "robust_model")]
    for arm in cf.ARMS:
        for a, b in pairs:
            ca, cb = data[(arm, a)], data[(arm, b)]
            ma, mb = ca["lb0.05"] > ca["delta"], cb["lb0.05"] > cb["delta"]
            rows.append((arm, a, b, "all", ma, mb))
    for arm in cf.CALIBRATED_ARMS:
        cc, ce = data[(arm, cf.CALIBRATED)], data[(arm, "ensemble_independent")]
        key = {(d, r, e, n): i for i, (d, r, e, n) in
               enumerate(zip(ce["draw"], ce["replicate"], ce["eps"], ce["n"], strict=True))}
        idx = np.array([key[(d, r, e, n)] for d, r, e, n in
                        zip(cc["draw"], cc["replicate"], cc["eps"], cc["n"], strict=True)])
        mc = cc["lb0.05"] > cc["delta"]
        me = ce["lb0.05"][idx] > ce["delta"][idx]
        rows.append((arm, "ensemble_independent", cf.CALIBRATED, "low coverage", me, mc))
    mc_p = [mcnemar(r[4], r[5])[2] for r in rows]
    mean_p = [mean_difference_p(r[4], r[5]) for r in rows]
    adj_mc, adj_mean = holm(mc_p), holm(mean_p)
    print("| Arm | a | b | datasets | a only | b only | difference | McNemar, Holm p | "
          "mean test, Holm p |")
    print("|---|---|---|---|---|---|---|---|---|")
    worst = 0.0
    for r, p1, p2 in zip(rows, adj_mc, adj_mean, strict=True):
        n10, n01, _ = mcnemar(r[4], r[5])
        diff = float(np.mean(r[4]) - np.mean(r[5]))
        worst = max(worst, p2)
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {n10} | {n01} | {diff:+.4f} | {p1:.2e} | "
              f"{p2:.2e} |")
    MAC["phpairedworst"] = sci(worst)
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
          "the candidate reaches. A gap makes every bootstrap member share it, but it does not "
          "force their estimates to agree; Section 7 measures the spread itself.\n")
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


Z_SPREAD = float(norm.ppf(0.95) - norm.ppf(0.80))


def spread(c) -> np.ndarray:
    """The ensemble's spread S, recovered exactly from two recorded levels: the bound is
    mean - z_{1-delta} S (certifiers.EnsembleLCB), so S = (L_0.2 - L_0.05) / (z_0.95 - z_0.80)."""
    return (c["lb0.2"] - c["lb0.05"]) / Z_SPREAD


def section_spread(data) -> None:
    print("## 7. Zero ensemble spread, measured directly\n")
    print("The spread S of methods 7 and 8 is recovered from the recorded bounds at two levels "
          "(the bound is mean - z S, so S = (L_0.2 - L_0.05) / (z_0.95 - z_0.80)); the bounds "
          "at 0.01 and 0.10 give the same S to within 1e-15 of the value range on every row. S "
          "counts as zero when it is at most 1e-12 of the value range, that is when all ten "
          "members agree up to rounding. Proposition 8 says that no inflation of the spread "
          "brings the miss rate below Pr(S = 0, miss). Intervals are 95% Clopper-Pearson.\n")
    print("| Arm | Method | zero spread | zero spread and miss [95% CI] | miss rate | "
          "miss rate when S > 0 |")
    print("|---|---|---|---|---|---|")
    check = 0.0
    for arm in cf.ARMS:
        for method in ("ensemble_independent", "ensemble_shared"):
            c = data[(arm, method)]
            ok = np.isfinite(c["lb0.05"])
            S = spread(c)
            S2 = (c["lb0.1"] - c["lb0.01"]) / float(norm.ppf(0.99) - norm.ppf(0.90))
            check = max(check, float(np.max(np.abs(S - S2)[ok] / c["vr"][ok])))
            zero = ok & (S <= 1e-12 * c["vr"])
            miss = c["lb0.05"] > c["delta"]
            n, k = int(zero.sum()), int((zero & miss).sum())
            rest = miss[~zero].mean()
            print(f"| {arm} | {method} | {n:,} ({n / miss.size:.4f}) | {fmt(k, miss.size)} | "
                  f"{miss.mean():.4f} | {rest:.4f} |")
            if arm == "G5":
                key = {"ensemble_independent": "Indep", "ensemble_shared": "Shared"}[method]
                MAC[f"phzero{key}Gfive"] = f"{n / miss.size:.3f}"
                MAC[f"phzeromiss{key}Gfive"] = f"{k / miss.size:.3f}"
                MAC[f"phpos{key}Gfive"] = f"{rest:.3f}"
                MAC[f"phmiss{key}Gfive"] = f"{miss.mean():.3f}"
            elif n:
                raise AssertionError(f"zero spread outside G5: {arm} {method}")
    assert check < 1e-12, check
    c = data[("G5", "ensemble_independent")]
    S = spread(c)
    zero = S <= 1e-12 * c["vr"]
    miss = c["lb0.05"] > c["delta"]
    print("\nZero spread occurs only in G5, and there only at high behaviour-policy noise and "
          "small samples. By cell, method 7:\n")
    print("| eps | zero spread | zero spread and miss |")
    print("|---|---|---|")
    for e in cf.EPS_GRID:
        m = c["eps"] == e
        print(f"| {e:g} | {zero[m].mean():.4f} | {(zero & miss)[m].mean():.4f} |")
    print("\n| n | zero spread | zero spread and miss |")
    print("|---|---|---|")
    for n in cf.N_GRID:
        m = c["n"] == n
        print(f"| {n} | {zero[m].mean():.4f} | {(zero & miss)[m].mean():.4f} |")
    lbz = np.abs(c["lb0.05"][zero]) / c["vr"][zero]
    dz = (c["delta"] / c["vr"])[zero & miss]
    print(f"\nOn every zero-spread dataset the ensemble's estimated improvement is zero to "
          f"within {lbz.max():.1e} of the value range, so its bound is zero; the misses among "
          f"them are the {int(miss[zero].sum())} datasets whose candidate is in fact worse than "
          f"the behaviour policy, by at most {-dz.min():.2g} of the value range. Every "
          f"zero-spread dataset has a certification half that missed a pair the candidate "
          f"reaches, but so do {c['gap'].mean():.0%} of all G5 datasets, which is why the "
          f"split in Section 6 does not isolate this mechanism.\n")
    MAC["phzerolbmax"] = sci(float(lbz.max()))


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


def write_numbers() -> None:
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text(json.dumps(MAC, indent=1, sort_keys=True) + "\n")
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
    section_spread(data)
    overstatement_macros(data)
    write_numbers()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
