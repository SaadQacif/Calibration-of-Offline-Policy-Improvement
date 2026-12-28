"""Check the active backend (OFFCAL_BACKEND) against rows computed by the numpy reference.

Reruns every dataset in a reference file with the current backend and compares, row by row, each
bound and every certify and miss decision. The fixture tests/fixtures/backend_check.csv holds
reference rows from finished parts of the study (L1 eps 0, F2, method 11). Exits with status 1
on any disagreement beyond floating-point rounding.

Usage: OFFCAL_BACKEND=torch python scripts/check_backend.py [reference.csv]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from offcal import backend
from offcal.parts import EPS_GRID, N_GRID, PARTS, run_job

DELTAS = ("lb_0.01", "lb_0.05", "lb_0.1", "lb_0.2")
TOL = 1e-9  # relative to the value range; rounding differences are near 1e-15


def main():
    ref_path = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/backend_check.csv")
    with ref_path.open(newline="") as fh:
        ref = list(csv.DictReader(fh))
    by_job = defaultdict(list)
    for r in ref:
        by_job[(r["part"], float(r["eps"]), float(r["n"]), int(float(r["replicate"])))].append(r)
    print(f"backend: {backend.describe()}; {len(by_job)} datasets, {len(ref)} rows")
    worst, decisions, rows_checked = 0.0, 0, 0
    for (part, eps, n, rep), rows in sorted(by_job.items()):
        job = (EPS_GRID.index(eps), N_GRID.index(int(n)), rep)
        new = {r["method"]: r for r in run_job(PARTS[part], job)}
        for r in rows:
            m = new[r["method"]]
            scale = float(r["value_range"])
            for col in DELTAS:
                a, b = float(r[col]), float(m[col])
                if np.isinf(a) or np.isinf(b):
                    assert a == b, (part, job, r["method"], col, a, b)
                    continue
                worst = max(worst, abs(a - b) / scale)
                truth = float(r["delta_true"])
                decisions += ((a > 0) != (b > 0)) + ((a > truth) != (b > truth))
            rows_checked += 1
    print(f"{rows_checked} rows: largest bound difference {worst:.2e} of the value range, "
          f"{decisions} certify or miss decisions differ")
    ok = worst <= TOL and decisions == 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
