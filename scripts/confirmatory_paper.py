"""Numbers and table of the confirmatory section of the paper.

Computed from the confirmatory result files with the conventions of
scripts/confirmatory_report.py (delta = 0.05, failures count as no claim, Clopper-Pearson 95%
intervals, low coverage meaning C* >= 10, power as the certification rate among datasets whose
improvement is at least a tenth of the value range), so that no number in that section is typed by
hand. Writes results/paper_numbers/confirmatory.json and, for LaTeX, the same numbers as macros and
the table in paper/generated, which is not committed.

Usage: python scripts/confirmatory_paper.py results/raw
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirmatory_figure import clopper_pearson  # noqa: E402

from offcal import confirmatory as cf  # noqa: E402

OUT = Path("paper/generated")
NUMBERS = Path("results/paper_numbers/confirmatory.json")
FAMILIES = ("G2", "G3", "G4", "G5", "G6")
NAME = {"G2": "Gtwo", "G3": "Gthree", "G4": "Gfour", "G5": "Gfive", "G6": "Gsix",
        "G4c0.1": "Gfourtenth", "G4c10": "Gfourten"}


def collect(raw: Path):
    miss, n, cert_big, big = Counter(), Counter(), Counter(), Counter()
    rows = failed = 0
    seconds = 0.0
    for arm in cf.ARMS:
        for e in range(len(cf.EPS_GRID)):
            with open(raw / f"conf_{arm}_e{e}.csv", newline="") as fh:
                for r in csv.DictReader(fh):
                    rows += 1
                    seconds += float(r["seconds"])
                    bad = r["failed"] == "True"
                    failed += bad
                    key = (arm, r["method"], float(r["cstar"]) >= cf.LOW_COVERAGE)
                    lb = float("-inf") if bad else float(r["lb_0.05"])
                    n[key] += 1
                    miss[key] += lb > float(r["delta_true"])
                    if float(r["delta_true"]) >= 0.1 * float(r["value_range"]):
                        big[key] += 1
                        cert_big[key] += lb > 0
    return miss, n, cert_big, big, rows, failed, seconds


def pool(counter, arm, method, low=None):
    return sum(v for (a, m, lw), v in counter.items()
               if a == arm and m == method and (low is None or lw == low))


def main(raw: Path) -> None:
    miss, n, cert_big, big, rows, failed, seconds = collect(raw)
    datasets = sum(pool(n, a, "hcope_eb") for a in cf.ARMS)

    def rate(arm, method, low=None):
        k, m = pool(miss, arm, method, low), pool(n, arm, method, low)
        lo, hi = clopper_pearson(k, m)
        return k / m, lo, hi, k, m

    def power(arm, method, low=None):
        return pool(cert_big, arm, method, low) / pool(big, arm, method, low)

    mac: dict[str, str] = {
        "confdatasets": f"{datasets:,}".replace(",", "{,}"),
        "confresults": f"{rows:,}".replace(",", "{,}"),
        "conffailures": str(failed),
        "confcpuhours": f"{seconds / 3600:.0f}",
        "confcaldatasets": f"{sum(pool(n, a, cf.CALIBRATED) for a in cf.CALIBRATED_ARMS):,}"
        .replace(",", "{,}"),
    }
    seven = {f: rate(f, "ensemble_independent", True)[0] for f in FAMILIES}
    twelve = {f: rate(f, cf.CALIBRATED, True)[0] for f in cf.CALIBRATED_ARMS}
    mac["confImin"], mac["confImax"] = f"{min(seven.values()):.3f}", f"{max(seven.values()):.3f}"
    mac["confIfactormin"] = f"{min(seven.values()) / 0.05:.1f}"
    mac["confIfactormax"] = f"{max(seven.values()) / 0.05:.1f}"
    seven_cal = [seven[f] for f in cf.CALIBRATED_ARMS]
    mac["confIcalmin"], mac["confIcalmax"] = f"{min(seven_cal):.3f}", f"{max(seven_cal):.3f}"
    mac["confIbmin"] = f"{min(twelve.values()):.3f}"
    mac["confIbmax"] = f"{max(twelve.values()):.3f}"
    loss = [power(f, "ensemble_independent", True) - power(f, cf.CALIBRATED, True)
            for f in cf.CALIBRATED_ARMS]
    mac["confpowerlossmin"], mac["confpowerlossmax"] = f"{min(loss):.3f}", f"{max(loss):.3f}"
    shared = [rate(f, "ensemble_shared", low)[0] for f in FAMILIES for low in (True, False)
              if pool(n, f, "ensemble_shared", low)]
    mac["confsharedmin"] = f"{100 * min(shared):.0f}"
    mac["confsharedmax"] = f"{100 * max(shared):.0f}"
    g4arms = ("G4", "G4c0.1", "G4c10")
    robust = [power(a, "robust_model", low) for a in g4arms for low in (True, False)]
    mac["confrobustpowermax"] = f"{max(robust):.2f}"
    mac["confrobustpowerGfive"] = f"{power('G5', 'robust_model'):.2f}"
    mac["confposteriorpowermin"] = f"{min(power(a, 'posterior') for a in g4arms):.3f}"
    for arm in g4arms:
        r, lo, hi, _, _ = rate(arm, "posterior")
        mac[f"confpost{NAME[arm]}"] = f"{r:.4f}"
        mac[f"confpost{NAME[arm]}short"] = f"{r:.3f}"
        mac[f"confpost{NAME[arm]}ci"] = f"[{lo:.4f}, {hi:.4f}]"
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text(json.dumps(mac, indent=1, sort_keys=True) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confirmatory.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(mac.items())))

    def line(label, arm, method, low=None):
        r, lo, hi, _, m = rate(arm, method, low)
        size = f"{m:,}".replace(",", "{,}")
        return f"{label} & {arm} & {size} & {r:.4f} [{lo:.4f}, {hi:.4f}] \\\\\n"

    body = ""
    for i, f in enumerate(FAMILIES):
        label = "I: method 7, low coverage" if i == 0 else ""
        body += line(label, f, "ensemble_independent", True)
    body += "\\midrule\n"
    for i, f in enumerate(cf.CALIBRATED_ARMS):
        body += line("I-b: method 12, low coverage" if i == 0 else "", f, cf.CALIBRATED, True)
    body += "\\midrule\n"
    body += line("II-a: posterior, matched prior", "G4", "posterior")
    body += line("II-b: posterior, misspecified", "G4c0.1", "posterior")
    body += line("", "G4c10", "posterior")
    body += "\\bottomrule\n"  # inside the file: after \input, a rule cannot open the next row
    (OUT / "confirmatory_table.tex").write_text(body)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
