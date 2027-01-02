"""Numbers and tables of the paper's development sections, computed from the raw result files.

Every number in those sections comes from here. Writes results/paper_numbers/development.json and,
for LaTeX, the same numbers as macros and the tables in paper/generated, which is not committed.

Usage: python scripts/paper_tables.py
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_report import load  # noqa: E402

from offcal.predictions import score  # noqa: E402
from offcal.runner import summarise, wilson  # noqa: E402
from offcal.theory import ensemble_miss_rate  # noqa: E402

RAW = Path("results/raw")
OUT = Path("paper/generated")
NUMBERS = Path("results/paper_numbers/development.json")
ORDER = ("hcope_t", "hcope_eb", "wis_bootstrap", "model_bootstrap", "posterior",
         "ensemble_independent", "ensemble_shared", "robust_model")
LABEL = {"hcope_t": "HCOPE, $t$", "hcope_eb": "HCOPE, emp.\\ Bernstein",
         "wis_bootstrap": "WIS bootstrap", "model_bootstrap": "Model bootstrap",
         "posterior": "Dirichlet posterior", "ensemble_independent": "Ensemble, indep.",
         "ensemble_shared": "Ensemble, shared", "robust_model": "Robust model",
         "spibb": "$\\Pi_b$-SPIBB", "fqe_bootstrap": "Bootstrapped FQE",
         "robust_uniform": "Uniform robust (11)", "ensemble_calibrated": "Calibrated ens.\\ (12)"}
MACRO = {}


DIGITS = dict(zip("0123456789", ("zero", "one", "two", "three", "four", "five", "six",
                                   "seven", "eight", "nine"), strict=True))


def macro(name: str, value) -> None:
    """LaTeX command names take letters only, so digits are spelled out (F1 -> Fone)."""
    MACRO["".join(DIGITS.get(ch, ch) for ch in name)] = value


def f3(x: float) -> str:
    return "--" if x != x else f"{x:.3f}"


def dev_files(family: str) -> list[str]:
    """The family's result files, or [] unless every cell has finished (a split run writes one
    file per eps cell and a .done marker when the cell ends)."""
    if family in ("F1", "F3"):
        p = RAW / f"dev_{family}.csv"
        return [str(p)] if p.exists() else []
    files = sorted(glob.glob(str(RAW / f"dev_{family}_e*.csv")))
    done = [f for f in files if Path(f).with_suffix(".done").exists()]
    return done if len(done) == 6 else []


def pooled(rows, fams, methods):
    lines = ["\\begin{tabular}{l" + "rr" * len(fams) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{f}}}" for f in fams) + " \\\\",
             "Method & " + " & ".join("miss rate & cert." for _ in fams) + " \\\\", "\\midrule"]
    for m in methods:
        cells = []
        for f in fams:
            rs = [r for r in rows if r["family"] == f and r["method"] == m]
            if not rs:
                cells.append("-- & --")
                continue
            (s,) = summarise(rs, keys=("method",))
            cells.append(f"{f3(s['bmr'])} & {f3(s['certified'])}")
            key = f"{m.replace('_', '')}{f}"
            macro(f"bmr{key}", f3(s["bmr"]))
            macro(f"bmrlo{key}", f3(s["bmr_lo"]))
            macro(f"bmrhi{key}", f3(s["bmr_hi"]))
            macro(f"cert{key}", f3(s["certified"]))
            worst = max(summarise(rs, keys=("eps", "n")), key=lambda c: c["bmr"])
            macro(f"worst{key}", f3(worst["bmr"]))
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def cells_above(rows, m, delta=0.05):
    per = summarise([r for r in rows if r["method"] == m], keys=("family", "eps", "n"))
    return sum(c["bmr_lo"] > delta for c in per), len(per)


def t_corrected(rows):
    """Post hoc: the t- and Monte-Carlo-corrected ensemble bound of Corollary 4,
    mean - t_{9, 0.95} sqrt(1.1) sd, recovered from the recorded bounds."""
    from scipy import stats

    z95, z80 = stats.norm.ppf(0.95), stats.norm.ppf(0.80)
    t = stats.t.ppf(0.95, 9) * np.sqrt(1.1)
    out = {}
    for f in sorted({r["family"] for r in rows}):
        rs = [r for r in rows if r["family"] == f and r["method"] == "ensemble_independent"]
        lb05 = np.array([r["lb_0.05"] for r in rs])
        sd = (np.array([r["lb_0.2"] for r in rs]) - lb05) / (z95 - z80)
        mean = lb05 + z95 * sd
        corrected = mean - t * sd
        miss = int(np.sum(corrected > np.array([r["delta_true"] for r in rs])))
        lo, hi = wilson(miss, len(rs))
        out[f] = (miss / len(rs), lo, hi)
        macro(f"tcorr{f}", f3(miss / len(rs)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fams = [f for f in ("F1", "F2", "F3") if dev_files(f)]
    # load in the Makefile's order (F1, F3, F2), so the bootstrap of statement S2 draws its cells
    # in the same order as scripts/score_t2.py and gives identical numbers
    rows = load(sum((dev_files(f) for f in ("F1", "F3", "F2") if f in fams), []))
    datasets = {(r["family"], r["eps"], r["n"], r["replicate"]) for r in rows}
    macro("datasetsdev", f"{len(datasets):,}")
    (OUT / "pooled.tex").write_text(pooled(rows, fams, ORDER) + "\n")
    for m in ORDER:
        k, n = cells_above(rows, m)
        macro(f"above{m.replace('_', '')}", f"{k}")
        macro("cellsdev", f"{n}")
    sp = [r for r in rows if r["method"] == "spibb"]
    worse = sum(r["delta_true"] < 0 for r in sp)
    macro("spibbworse", f"{worse}")
    macro("spibbcert", f"{sum(r['lb_0.05'] > 0 for r in sp)}")
    macro("spibbn", f"{len(sp):,}")
    nonimp = np.mean([r["delta_true"] <= 1e-9 * r["value_range"] for r in rows
                      if r["method"] == "hcope_t"])
    macro("noimprove", f"{nonimp:.4f}")
    t_corrected(rows)
    macro("corfour", f3(ensemble_miss_rate(1.0 / np.sqrt(1.1), 0.0, 10, 0.05)))

    # T2 prediction
    ens = [r for r in rows if r["method"] in ("ensemble_independent", "ensemble_shared")]
    for r in ens:
        r["cert_misses_support"] = str(r["cert_misses_support"])
    res = score(ens)
    names = {"statement1": "S1", "statement2": "S2", "statement3": "S3", "statement4": "S4"}
    lines = ["\\begin{tabular}{lll}", "\\toprule", "Statement & Verdict & Evidence \\\\",
             "\\midrule"]
    s1, s2, s3, s4 = (res[k] for k in names)
    ev1 = (f"{s1.get('cells', 0)} cells, miss rate {f3(s1.get('bmr', float('nan')))}, "
           f"Wilson lower {f3(s1.get('wilson', (float('nan'),))[0])}")
    ev2 = (f"{s2.get('cells', 0)} cells, pooled $z = {s2.get('z_pool', float('nan')):.2f}$, "
           f"max $|z| = {s2.get('max_abs_z', float('nan')):.2f}$")
    p3 = s3.get("p", float("nan"))
    mant, exp = f"{p3:.1e}".split("e")
    ev3 = f"$z = {s3.get('z', float('nan')):.2f}$, $p = {mant} \\times 10^{{{int(exp)}}}$"
    ev4 = (f"{s4['shared_only']} vs {s4['independent_only']} discordant, "
           f"$\\hat\\kappa$ lower in {s4['kappa_lower_cells']} of {s4['cells']} cells")
    for (k, label), ev in zip(names.items(), (ev1, ev2, ev3, ev4), strict=True):
        lines.append(f"{label} & {res[k]['verdict']} & {ev} \\\\")
        macro(f"verdict{label}", res[k]["verdict"])
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "t2.tex").write_text("\n".join(lines) + "\n")
    macro("ttwozpool", f"{s2.get('z_pool', float('nan')):.2f}")
    macro("ttwomaxz", f"{s2.get('max_abs_z', float('nan')):.2f}")
    macro("ttwocells", f"{s2.get('cells', 0)}")
    macro("tonebmr", f3(s1.get("bmr", float("nan"))))
    macro("tonecells", f"{s1.get('cells', 0)}")
    Path("results/t2_score.json").write_text(json.dumps(
        {k: {kk: vv for kk, vv in v.items() if kk != "cell_z"} for k, v in res.items()
         if k != "cells"}, indent=1, default=str) + "\n")

    # extensions: method 11 against method 10, method 12 against the ensemble it calibrates
    from extensions_report import finished, retimed

    lin = load(dev_files("L1")) if dev_files("L1") else []
    ext11 = load(finished("ext_robust_uniform_*.csv"))
    ext12_raw = load(finished("ext_ensemble_calibrated_*.csv"))
    ext12 = retimed(ext12_raw, "ext_ensemble_calibrated_*.retimed.csv")
    if ext11 and ext12 and len({r["eps"] for r in lin}) == 6:
        lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
                 " & \\multicolumn{3}{c}{Ensemble, indep.} & "
                 "\\multicolumn{3}{c}{Calibrated ens.\\ (12)} \\\\",
                 "Family & miss rate & cert. & cells & miss rate & cert. & cells \\\\",
                 "\\midrule"]
        for f in ("F1", "F2", "F3", "L1"):
            src = lin if f == "L1" else rows
            base = [r for r in src if r["family"] == f and r["method"] == "ensemble_independent"
                    and r["replicate"] % 5 == 0]
            mine = [r for r in ext12 if r["family"] == f]
            out = []
            for tag, rs in (("ens", base), ("cal", mine)):
                (s,) = summarise(rs, keys=("method",))
                above = sum(c["bmr_lo"] > 0.05 for c in summarise(rs, keys=("eps", "n")))
                out.append(f"{f3(s['bmr'])} & {f3(s['certified'])} & {above}")
                macro(f"{tag}bmr{f}", f3(s["bmr"]))
                macro(f"{tag}cert{f}", f3(s["certified"]))
                macro(f"{tag}above{f}", f"{above}")
            lines.append(f"{f} & " + " & ".join(out) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (OUT / "extensions.tex").write_text("\n".join(lines) + "\n")
        raw_l1 = [r for r in ext12_raw if r["family"] == "L1"]
        macro("caltimeouts", f"{sum(r['failed'] for r in raw_l1)}")
        macro("caltimeoutmiss",
              f3(summarise(raw_l1, keys=("method",), failures="claim")[0]["bmr"]))
        macro("caltimeoutcert", f3(summarise(raw_l1, keys=("method",))[0]["certified"]))

    # ablations: the largest effects, on the same datasets as the study
    abl = load(finished("abl_*.csv"))
    if abl:
        def rate(rs, m, f):
            pick = [r for r in rs if r["method"] == m and r["family"] == f]
            return f3(summarise(pick, keys=("method",))[0]["bmr"])

        fifth = [r for r in rows if r["replicate"] % 5 == 0]
        for m, short in (("model_bootstrap", "boot"), ("ensemble_independent", "ens")):
            macro(f"reuse{short}Ftwo", rate([r for r in abl if r["ablation"] == "reuse"], m, "F2"))
            macro(f"study{short}Ftwo", rate(fifth, m, "F2"))
        for a, short in (("alpha0.1", "weak"), ("alpha10", "strong")):
            ra = [dict(r, method="posterior") for r in abl if r["ablation"] == a]
            macro(f"prior{short}Fone", rate(ra, "posterior", "F1"))
            macro(f"priorcert{short}Ftwo",
                  f3(summarise([r for r in ra if r["family"] == "F2"],
                               keys=("method",))[0]["certified"]))
        macro("studypostFone", rate(fifth, "posterior", "F1"))
        macro("studypostcertFtwo",
              f3(summarise([r for r in fifth if r["family"] == "F2" and r["method"]
                            == "posterior"], keys=("method",))[0]["certified"]))

    # linear family
    if len({r["eps"] for r in lin}) == 6:
        methods = ORDER + ("fqe_bootstrap", "spibb", "robust_uniform")
        (OUT / "linear.tex").write_text(pooled(lin, ["L1"], methods) + "\n")
        macro("datasetslin", f"{len({(r['eps'], r['n'], r['replicate']) for r in lin}):,}")
        for d, name in ((0.01, "one"), (0.1, "ten"), (0.2, "twenty")):
            (s,) = summarise([r for r in lin if r["method"] == "fqe_bootstrap"], delta=d,
                             keys=("method",))
            macro(f"fqelevel{name}", f3(s["bmr"]))
        for m, short in (("fqe_bootstrap", "fqe"), ("posterior", "post"),
                         ("ensemble_independent", "ens"), ("model_bootstrap", "boot")):
            for s in summarise([r for r in lin if r["method"] == m], keys=("n",)):
                word = {50: "fifty", 200: "twohundred", 1000: "thousand",
                        5000: "fivethousand"}[int(s["n"])]
                macro(f"lin{short}n{word}", f3(s["bmr"]))
            cells = summarise([r for r in lin if r["method"] == m], keys=("eps", "n"))
            macro(f"linabove{short}", f"{sum(c['bmr_lo'] > 0.05 for c in cells)}")
        diag = RAW / "diag_l1_prior.csv"
        if diag.exists():
            d = load([str(diag)])
            for m, short in (("posterior_a0.1", "weak"), ("posterior_a10", "strong")):
                (s,) = summarise([r for r in d if r["method"] == m], keys=("method",))
                macro(f"linprior{short}", f3(s["bmr"]))
            base = [r for r in lin if r["method"] == "posterior" and r["n"] == 1000
                    and r["replicate"] % 5 == 0]
            macro("linpriorone", f3(summarise(base, keys=("method",))[0]["bmr"]))

    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text(json.dumps(MACRO, indent=1, sort_keys=True) + "\n")
    with (OUT / "numbers.tex").open("w") as fh:
        for k, v in sorted(MACRO.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"{len(MACRO)} macros -> {OUT}")


if __name__ == "__main__":
    main()
