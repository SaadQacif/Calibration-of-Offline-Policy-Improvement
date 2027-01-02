"""Independent recomputation of the confirmatory statistics from the raw rows.

This script shares no code with the study: it reads the raw CSV files with the standard library,
computes the Clopper-Pearson intervals from the beta quantiles in scipy.stats, applies the decision
rules of PREREGISTRATION.md, Section 6, as written there, and computes the post hoc
partial-conjunction p-values of docs/derivations.md, Section 8. It then compares every count,
interval, class and verdict with results/confirmatory.md, and the partial-conjunction p-values
with paper/generated/posthoc.tex, and exits with status 1 on any difference.

Usage:
    python -I scripts/independent_recomputation.py results/raw \
        > results/independent_recomputation.md
"""

import csv
import math
import re
import sys
from pathlib import Path

from scipy.stats import beta, binom

ARMS = ("G2", "G3", "G4", "G4c0.1", "G4c10", "G5", "G6")
FAMILIES = ("G2", "G3", "G4", "G5", "G6")
TAU, LOW, ALPHA = 0.10, 10.0, 0.05
ROOT = Path(__file__).resolve().parents[1]


def cp(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(ALPHA / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - ALPHA / 2, k + 1, n - k))
    return lo, hi


def load(raw: Path) -> dict:
    """(arm, method) -> list of (low coverage, miss with failures as no claim, failed)."""
    out: dict = {}
    for arm in ARMS:
        for e in range(6):
            with open(raw / f"conf_{arm}_e{e}.csv", newline="") as fh:
                for r in csv.DictReader(fh):
                    failed = r["failed"] == "True"
                    lb = -math.inf if failed else float(r["lb_0.05"])
                    out.setdefault((arm, r["method"]), []).append(
                        (float(r["cstar"]) >= LOW, lb > float(r["delta_true"]), failed))
    return out


def classify(lo: float, hi: float) -> str:
    return "above" if lo > TAU else "below" if hi < TAU else "unresolved"


def counts(rows, low_only: bool, failures_as_misses: bool) -> tuple[int, int]:
    sel = [r for r in rows if r[0] or not low_only]
    return sum(r[1] or (failures_as_misses and r[2]) for r in sel), len(sel)


def main(raw: Path) -> int:
    data = load(raw)
    report = (ROOT / "results/confirmatory.md").read_text()
    posthoc = (ROOT / "paper/generated/posthoc.tex").read_text()
    problems: list[str] = []
    print("# Independent recomputation of the confirmatory statistics\n")
    print("Computed by `scripts/independent_recomputation.py`, which shares no code with the "
          "study, from the raw rows; every line is compared with the reported value.\n")
    print("| Quantity | recomputed | reported | agrees |")
    print("|---|---|---|---|")

    def row(name: str, mine: str, reported: str | None) -> None:
        ok = reported is not None and mine == reported
        if not ok:
            problems.append(name)
        print(f"| {name} | {mine} | {reported if reported is not None else 'not found'} | "
              f"{'yes' if ok else 'NO'} |")

    def reported_rate(label: str, line_start: str, nth: int = 0) -> str | None:
        for line in report.splitlines():
            if line.startswith(line_start):
                cells = re.findall(r"(\d\.\d{4}) \[(\d\.\d{4}), (\d\.\d{4})\] \((\d+) of (\d+)\)",
                                   line)
                if len(cells) > nth:
                    return "{} [{}, {}] ({} of {})".format(*cells[nth])
        return None

    def fmt(k: int, n: int) -> str:
        lo, hi = cp(k, n)
        return f"{k / n:.4f} [{lo:.4f}, {hi:.4f}] ({k} of {n})"

    classes = {}
    for fam in FAMILIES:
        rows = data[(fam, "ensemble_independent")]
        k, n = counts(rows, True, False)
        kf, _ = counts(rows, True, True)
        row(f"I, {fam}, method 7, low coverage", fmt(k, n), reported_rate(fam, f"| {fam} |", 0))
        classes[fam] = (classify(*cp(k, n)), classify(*cp(kf, n)))
    verdict_i = ("supported" if sum(c[0] == "above" for c in classes.values()) >= 3 else
                 "rejected" if sum(c[0] == "below" for c in classes.values()) >= 3 else
                 "inconclusive")
    verdict_if = ("supported" if sum(c[1] == "above" for c in classes.values()) >= 3 else
                  "rejected" if sum(c[1] == "below" for c in classes.values()) >= 3 else
                  "inconclusive")
    m = re.search(r"\| Investigation I \| (\w+) \| (\w+) \|", report)
    row("I, verdict (failures as no claim)", verdict_i, m.group(1) if m else None)
    row("I, verdict (failures as misses)", verdict_if, m.group(2) if m else None)

    cls_b = {}
    for fam in ("G2", "G3", "G4"):
        k, n = counts(data[(fam, "ensemble_calibrated")], True, False)
        in_ib = report[report.index("## Investigation I-b"):]
        line = next((x for x in in_ib.splitlines() if x.startswith(f"| {fam} |")), "")
        cells = re.findall(r"(\d\.\d{4}) \[(\d\.\d{4}), (\d\.\d{4})\] \((\d+) of (\d+)\)", line)
        row(f"I-b, {fam}, method 12, low coverage", fmt(k, n),
            "{} [{}, {}] ({} of {})".format(*cells[0]) if cells else None)
        cls_b[fam] = classify(*cp(k, n))
    verdict_ib = ("supported" if sum(c == "below" for c in cls_b.values()) >= 2 else
                  "rejected" if sum(c == "above" for c in cls_b.values()) >= 2 else
                  "inconclusive")
    m = re.search(r"\| Investigation I-b, method 12 \| (\w+) \|", report)
    row("I-b, verdict", verdict_ib, m.group(1) if m else None)

    k, n = counts(data[("G4", "posterior")], False, False)
    lo, hi = cp(k, n)
    v2a = ("supported" if 0.04 <= lo and hi <= 0.06 else
           "rejected" if hi < 0.04 or lo > 0.06 else "inconclusive")
    m = re.search(r"II-a, G4: (\S+ \[\S+ \S+\] \(\d+ of \d+\)); equivalence to 0.05 within 0.01: "
                  r"(\w+)", report)
    row("II-a, G4, posterior", fmt(k, n), m.group(1) if m else None)
    row("II-a, verdict", v2a, m.group(2) if m else None)
    passes = []
    for arm in ("G4c0.1", "G4c10"):
        k, n = counts(data[(arm, "posterior")], False, False)
        lo, hi = cp(k, n)
        passes.append("passes" if hi <= 0.10 else "fails" if lo > 0.10 else "undecided")
        m = re.search(rf"II-b, {re.escape(arm)}: (\S+ \[\S+ \S+\] \(\d+ of \d+\)); at most 0.10: "
                      r"(\w+)", report)
        row(f"II-b, {arm}, posterior", fmt(k, n), m.group(1) if m else None)
        row(f"II-b, {arm}, class", passes[-1], m.group(2) if m else None)
    v2b = ("supported" if all(p == "passes" for p in passes) else
           "rejected" if any(p == "fails" for p in passes) else "inconclusive")
    m = re.search(r"\| Investigation II-b \| (\w+) \|", report)
    row("II-b, verdict", v2b, m.group(1) if m else None)

    def p_below(k: int, n: int) -> float:
        # H0: mean miss probability >= TAU; valid for heterogeneous trials when
        # k <= n TAU - 1 (Hoeffding, 1956)
        return float(binom.cdf(k, n, TAU)) if k <= n * TAU - 1 else 1.0

    def sci(x: float) -> str:
        e = math.floor(math.log10(x))
        mant = x / 10**e
        if round(mant, 1) >= 10:
            mant, e = mant / 10, e + 1
        return f"{mant:.1f} \\times 10^{{{e}}}"

    ps = sorted(p_below(*counts(data[(f, "ensemble_independent")], True, False))
                for f in FAMILIES)
    pc_i = 3 * ps[2]
    m = re.search(r"\\newcommand\{\\phIpc\}\{(.*)\}\s*$", posthoc, re.M)
    row("Partial conjunction, I, p^{3/5}", sci(pc_i), m.group(1) if m else None)
    ps_b = sorted(p_below(*counts(data[(f, "ensemble_calibrated")], True, False))
                  for f in ("G2", "G3", "G4"))
    pc_ib = 2 * ps_b[1]
    m = re.search(r"\\newcommand\{\\phIbpc\}\{(.*)\}\s*$", posthoc, re.M)
    row("Partial conjunction, I-b, p^{2/3}", sci(pc_ib), m.group(1) if m else None)

    print(f"\n{len(problems)} differences.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
