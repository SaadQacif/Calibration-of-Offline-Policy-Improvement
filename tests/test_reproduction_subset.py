"""The prespecified subset of confirmatory datasets (scripts/reproduction_subset.py), recomputed
from the seeds on this machine, matches the recorded rows: every bound and true improvement to
1e-9 of the value range, every miss and certification decision exactly."""

import csv
import math
from pathlib import Path

import pytest

from offcal import confirmatory as cf

pytestmark = pytest.mark.skipif(not cf.heldout_allowed(),
                                reason="held-out arms are served only under the freeze tag")
FIXTURE = Path(__file__).parent / "fixtures/confirmatory_subset.csv"
FLOATS = ("cstar", "c_candidate", "delta_true", "value_range", *(f"lb_{d:g}" for d in cf.DELTAS))


def _recorded() -> dict:
    out: dict = {}
    with open(FIXTURE, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["family"], int(r["eps_index"]), int(r["n_index"]), int(r["replicate"]))
            out.setdefault(key, {})[r["method"]] = r
    return out


RECORDED = _recorded()


def test_subset_is_the_prespecified_one():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from reproduction_subset import subset
    assert sorted(RECORDED) == sorted(subset()) and len(RECORDED) == 42


@pytest.mark.parametrize("key", sorted(RECORDED))
def test_recomputed_rows_match_the_recorded_rows(key):
    arm, e, j, r = key
    rows = {x["method"]: x for x in cf.run_dataset(arm, e, j, r)}
    want = RECORDED[key]
    assert set(rows) == set(want)
    for method, w in want.items():
        got = rows[method]
        assert str(got["failed"]) == w["failed"] and int(got["draw"]) == int(w["draw"])
        vr = float(w["value_range"])
        for f in FLOATS:
            a, b = float(got[f]), float(w[f])
            if math.isinf(b):
                assert a == b, (method, f)
            else:
                assert abs(a - b) <= 1e-9 * max(vr, 1.0), (method, f, a, b)
        for d in cf.DELTAS:
            lb_a, lb_b = float(got[f"lb_{d:g}"]), float(w[f"lb_{d:g}"])
            d_a, d_b = float(got["delta_true"]), float(w["delta_true"])
            assert (lb_a > d_a) == (lb_b > d_b) and (lb_a > 0) == (lb_b > 0)
