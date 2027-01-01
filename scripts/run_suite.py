"""Run one certifier on the calibration suite and print its report (roadmap step 15).

Usage: python scripts/run_suite.py path/to/file.py:ClassName [--reps 1000] [--workers 4]
                                   [--families F1 F2 F3] [--out rows.csv] [--json report.json]
The class is built with no arguments.
"""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

from offcal.suite import FAMILIES, evaluate, report


def load(spec: str):
    path, _, name = spec.rpartition(":")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if module_spec is None or module_spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, name)()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("certifier", help="file.py:ClassName")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="CSV of the per-dataset rows")
    ap.add_argument("--json", default=None, help="JSON of the report")
    args = ap.parse_args()
    rows = evaluate(load(args.certifier), args.families, reps=args.reps, workers=args.workers)
    rep = report(rows)
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1, default=float))
    print(f"suite {rep['suite_version']}, {rep['datasets']} datasets, delta = {rep['delta']}")
    print(f"failures {rep['failures']}, rows with non-nested bounds {rep['non_nested']}")
    print(f"bound-miss rate {rep['bmr']:.4f} [{rep['bmr_lo']:.4f}, {rep['bmr_hi']:.4f}], "
          f"power {rep['power']:.3f}, cells with miss rate above delta: "
          f"{rep['cells_above_delta']} of {len(rep['cells'])}")
    w = rep["worst_cell"]
    print(f"worst cell {w['family']} eps {w['eps']} n {w['n']}: {w['bmr']:.3f}")
    print("calibration curve (pooled per family):")
    for c in rep["curve"]:
        print(f"  {c['group']}  delta {c['delta']:<5g} miss {c['bmr']:.4f} "
              f"[{c['bmr_lo']:.4f}, {c['bmr_hi']:.4f}]")


if __name__ == "__main__":
    main()
