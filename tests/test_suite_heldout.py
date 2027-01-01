"""The held-out suite reproduces the confirmatory study's rows (needs the freeze tag)."""

import numpy as np
import pytest

from offcal import confirmatory as cf
from offcal import suite

pytestmark = pytest.mark.skipif(not cf.heldout_allowed(),
                                reason="held-out arms are served only under the freeze tag")

FIELDS = ("family", "draw", "eps", "n", "replicate", "cstar", "c_candidate", "delta_true",
          "value_range", "cert_misses_support", "method", "failed",
          *(f"lb_{d:g}" for d in cf.DELTAS))


@pytest.mark.parametrize("arm,e,j,r", [("G2", 2, 0, 3), ("G4c10", 1, 1, 7), ("G6", 4, 0, 41)])
@pytest.mark.parametrize("name", ["hcope_eb", "posterior", "ensemble_independent"])
def test_heldout_rows_match_the_study(arm, e, j, r, name):
    k = cf.ALL_METHODS.index(name)
    method = cf.methods()[k]
    study = next(row for row in cf.run_dataset(arm, e, j, r) if row["method"] == name)
    (ours,) = suite.heldout_rows(method, arm, e, j, r, cf.DELTAS, position=k)
    for f in FIELDS:
        a, b = study[f], ours[f]
        if isinstance(a, float) and np.isnan(a):
            assert np.isnan(b)
        else:
            assert a == b, f


def test_heldout_version_and_rows():
    v = suite.suite_version(heldout=True)
    assert v.startswith(f"{suite.PROTOCOL}-h") and v != suite.suite_version()
    rows = suite.evaluate(cf.methods()[0], families=["G2"], eps_index=[5], n_index=[0], reps=2)
    assert len(rows) == 2 and {r["suite_version"] for r in rows} == {v}
    assert suite.report(rows)["datasets"] == 2


def test_heldout_refuses_track_b():
    class TrackB:
        name = "b"

        def fit(self, problem, data, deltas, rng):
            raise AssertionError

    with pytest.raises(ValueError, match="Track A"):
        suite.evaluate(TrackB(), families=["G2"], eps_index=[0], n_index=[0], reps=1)


def test_heldout_replicates_are_limited_to_the_study_grid():
    with pytest.raises(ValueError, match="at most 1000"):
        suite.evaluate(cf.methods()[0], families=["G4"], eps_index=[0], n_index=[0], reps=1001)


def test_heldout_malformed_output_is_a_failure():
    class Wrong:
        name = "wrong"

        def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
            return [[0.0]]

    rows = suite.evaluate(Wrong(), families=["G2"], eps_index=[5], n_index=[0], reps=1)
    assert rows[0]["failed"] and "shape" in rows[0]["error"]
