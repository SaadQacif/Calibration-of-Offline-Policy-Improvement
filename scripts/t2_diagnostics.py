"""Post hoc diagnostics of the T2 prediction (docs/development_study.md): why statement S2
failed. Written after the development study was scored, so nothing here was predicted.

For each scored cell of the independent-target ensemble it reports the skewness and excess
kurtosis of the error of the ensemble mean A, the correlation between A and the ensemble's spread
S (Proposition 4 assumes them independent), and the miss rate in the halves of the cell with the
smaller and the larger spread.

Usage: python scripts/t2_diagnostics.py results/raw/dev_F1.csv results/raw/dev_F2_e*.csv ...
"""

import csv
import sys

import numpy as np
from scipy import stats

from offcal.predictions import cell_summary, cells


def main():
    rows = []
    for path in sys.argv[1:]:
        with open(path, newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r["method"] == "ensemble_independent"]
    print("| family | n | eps | miss | predicted | skew(A) | kurt(A) | corr(A, S) | "
          "miss, small S | miss, large S |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    by_family: dict[str, list] = {}
    for (fam, n, eps), rs in sorted(cells(rows, "ensemble_independent").items()):
        s = cell_summary(rs)
        a, sd, miss = s["a"], s["sd"], s["miss"]
        small = sd <= np.median(sd)
        corr = float(np.corrcoef(a, sd)[0, 1])
        by_family.setdefault(fam, []).append((corr, abs(s["bmr"] - s["predicted"])))
        print(f"| {fam} | {n} | {eps:g} | {s['bmr']:.3f} | {s['predicted']:.3f} | "
              f"{stats.skew(a):.2f} | {stats.kurtosis(a):.1f} | {corr:+.2f} | "
              f"{miss[small].mean():.3f} | {miss[~small].mean():.3f} |")
    print()
    allc = [c for v in by_family.values() for c in v]
    rho = stats.spearmanr([c[0] for c in allc], [c[1] for c in allc]).statistic
    for fam, v in sorted(by_family.items()):
        c = np.array(v)
        print(f"{fam}: median corr(A, S) {np.median(c[:, 0]):+.2f}, "
              f"median |miss - predicted| {np.median(c[:, 1]):.3f}")
    print(f"Spearman correlation over cells between corr(A, S) and |miss - predicted|: {rho:+.2f}")


if __name__ == "__main__":
    main()
