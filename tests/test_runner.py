"""Experiment runner: reproducibility, truth bookkeeping and the summary statistics."""

import numpy as np
import pytest
from scipy import stats

from offcal.certifiers import HCOPEStudentT, WISBootstrap
from offcal.runner import family_mdp, run_dataset, summarise, wilson


def test_rows_are_reproducible_and_carry_the_truth():
    methods = [HCOPEStudentT(), WISBootstrap(n_boot=200)]
    a = run_dataset("F3", 2, 0.5, 0, 50, 7, 200, methods)
    b = run_dataset("F3", 2, 0.5, 0, 50, 7, 200, methods)
    def strip(rows):
        return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]

    assert strip(a) == strip(b)
    assert [r["method"] for r in a] == ["hcope_t", "wis_bootstrap"]
    assert a[0]["delta_true"] == a[1]["delta_true"]  # same data, same candidate
    assert {"lb_0.01", "lb_0.05", "lb_0.1", "lb_0.2"} <= set(a[0])
    c = run_dataset("F3", 2, 0.5, 0, 50, 8, 200, methods)
    assert c[0]["lb_0.05"] != a[0]["lb_0.05"]


def test_random_family_spreads_replicates_over_fifty_draws():
    assert [family_mdp("F1", r, 200)[1] for r in (0, 3, 4, 199)] == [0, 0, 1, 49]
    assert family_mdp("F1", 999, 1000)[1] == 49


def test_runner_refuses_held_out_families():
    with pytest.raises(ValueError, match="held-out"):
        family_mdp("G1", 0, 200)


def test_wilson_matches_a_direct_computation():
    lo, hi = wilson(10, 200)
    z = stats.norm.ppf(0.975)
    p = 0.05
    centre = (p + z**2 / 400) / (1 + z**2 / 200)
    half = z * np.sqrt(p * 0.95 / 200 + z**2 / 160_000) / (1 + z**2 / 200)
    assert (lo, hi) == pytest.approx((centre - half, centre + half))
    assert wilson(0, 100)[0] == pytest.approx(0.0, abs=1e-12)


def test_summary_counts_false_certifications_and_power():
    base = dict(family="F3", eps=0.5, n=50, method="m", seconds=0.0, cstar=1.0, value_range=10.0)
    rows = [dict(base, delta_true=-0.1, **{"lb_0.05": 0.2}),   # false certification
            dict(base, delta_true=0.0, **{"lb_0.05": -1.0}),   # no improvement, not certified
            dict(base, delta_true=2.0, **{"lb_0.05": 0.5}),    # true and large: counts for power
            dict(base, delta_true=2.0, **{"lb_0.05": -0.5})]
    (s,) = summarise(rows)
    assert s["datasets"] == 4 and s["fir"] == 0.25 and s["certified"] == 0.5
    assert s["power"] == 0.5 and s["power_n"] == 2 and s["no_improvement"] == 0.5
    assert s["bmr"] == 0.25  # only the first bound lies above its Delta
    assert s["fir"] <= s["bmr"]


def test_track_b_rows_carry_the_improvement_of_their_own_policy():
    from offcal.trackb import SPIBB

    a, b = run_dataset("F3", 3, 0.75, 1, 200, 0, 200, [HCOPEStudentT(), SPIBB(n_wedge=10)])
    assert a["track"] == "A" and b["track"] == "B"
    assert "rho_delta_true" in b and b["c_candidate"] >= 1.0
    # SPIBB's own policy differs from the shared candidate, so its improvement can differ
    assert np.isfinite(b["delta_true"]) and np.isfinite(b["rho_delta_true"])
