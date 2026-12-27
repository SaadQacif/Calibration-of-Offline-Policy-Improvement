"""Reproducibility: canonical digests, and a fixed digest of a small study run.

The pinned digest below was computed on the development machine. If CI (another machine and BLAS
build) gives the same digest, the study's raw results reproduce across machines to 9 significant
digits.
"""

from offcal.certifiers import track_a_methods
from offcal.reproduce import row_digest
from offcal.runner import run_dataset
from offcal.trackb import SPIBB

PINNED_DIGEST = "c89667196fdb4ca13fc34a9b6bde7d2327ea16d25fef1033da30acc497056202"


def test_digest_ignores_timing_order_and_last_bits():
    a = [{"family": "F1", "replicate": 0, "method": "m", "seconds": 0.1, "lb": 0.1 + 1e-15},
         {"family": "F1", "replicate": 1, "method": "m", "seconds": 0.2, "lb": -float("inf")}]
    b = [dict(a[1], seconds=9.0), dict(a[0], lb=0.1, seconds=3.0)]
    assert row_digest(a) == row_digest(b)
    c = [dict(a[0], lb=0.1001), a[1]]
    assert row_digest(a) != row_digest(c)


def small_run():
    methods = track_a_methods() + [SPIBB(n_wedge=5.0)]
    rows = []
    for fam, e, eps, j, n in (("F1", 2, 0.5, 1, 200), ("F2", 4, 0.9, 0, 50),
                              ("F3", 5, 1.0, 1, 200)):
        for r in (0, 1, 999):
            rows += run_dataset(fam, e, eps, j, n, r, 1000, methods)
    return rows


def test_small_study_run_matches_the_pinned_digest():
    assert row_digest(small_run()) == PINNED_DIGEST

