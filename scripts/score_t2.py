"""Score the T2 prediction (docs/derivations.md §3.3) on the development study's rows.

Usage: python scripts/score_t2.py results/raw/dev_F1.csv results/raw/dev_F2.csv ...
"""

import csv
import json
import sys

from offcal.predictions import score


def main():
    rows = []
    for path in sys.argv[1:]:
        with open(path, newline="") as fh:
            rows.extend(r for r in csv.DictReader(fh)
                        if r["method"] in ("ensemble_independent", "ensemble_shared"))
    result = score(rows)
    cells = result.pop("cells")
    for name, verdict in result.items():
        verdict = {k: v for k, v in verdict.items() if k != "cell_z"}
        print(name, json.dumps(verdict, default=str))
    print("\n| family | n | eps | BMR | predicted | kappa | lambda | support missed |")
    print("|---|---|---|---|---|---|---|---|")
    for (fam, n, eps), c in sorted(cells.items()):
        print(f"| {fam} | {n} | {eps:g} | {c['bmr']:.3f} | {c['predicted']:.3f} | "
              f"{c['kappa']:.3f} | {c['lam']:+.3f} | {c['support_missed']:.3f} |")


if __name__ == "__main__":
    main()
