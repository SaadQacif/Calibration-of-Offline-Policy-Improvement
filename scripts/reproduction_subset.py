"""A prespecified subset of the confirmatory datasets, recomputed from the seeds and compared with
the recorded rows (docs/confirmatory_study.md, Reproduction).

The subset is fixed by the rule below, written before any of its datasets was recomputed: for
each of the 42 parts (arm, behaviour mix), one sample-size index and one replicate are drawn with
numpy's default generator seeded 20270101, in the order of offcal.confirmatory.ARMS and EPS_GRID.
`--write-fixture` copies the recorded rows of those 42 datasets from the raw results into
tests/fixtures/confirmatory_subset.csv; tests/test_reproduction_subset.py recomputes them, on
whatever machine runs the tests, and compares every field.

Usage: python scripts/reproduction_subset.py --write-fixture results/raw
"""

import csv
import sys
from pathlib import Path

import numpy as np

from offcal import confirmatory as cf

SEED = 20270101
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/confirmatory_subset.csv"
FIELDS = tuple(f for f in cf.FIELDS if f != "seconds")


def subset() -> list[tuple[str, int, int, int]]:
    """(arm, eps index, n index, replicate) for the 42 prespecified datasets."""
    rng = np.random.default_rng(SEED)
    out = []
    for arm in cf.ARMS:
        for e in range(len(cf.EPS_GRID)):
            j = int(rng.integers(len(cf.N_GRID)))
            r = int(rng.integers(cf.R))
            out.append((arm, e, j, r))
    return out


def write_fixture(raw: Path) -> None:
    rows = []
    for arm, e, j, r in subset():
        n = cf.N_GRID[j]
        with open(raw / f"conf_{arm}_e{e}.csv", newline="") as fh:
            got = [x for x in csv.DictReader(fh) if int(x["n"]) == n and int(x["replicate"]) == r]
        if not got:
            raise SystemExit(f"{arm} e{e} n={n} r={r} not found")
        rows += [{f: x[f] for f in FIELDS} | {"eps_index": e, "n_index": j} for x in got]
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    with open(FIXTURE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["eps_index", "n_index", *FIELDS])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows of {len(subset())} datasets -> {FIXTURE}")


if __name__ == "__main__":
    if sys.argv[1:2] != ["--write-fixture"] or len(sys.argv) != 3:
        raise SystemExit(__doc__)
    write_fixture(Path(sys.argv[2]))
