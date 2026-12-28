"""Experiment runner: reproducibility, truth bookkeeping and the summary statistics."""

import numpy as np
import pytest
from scipy import stats

from offcal.certifiers import HCOPEStudentT, WISBootstrap
from offcal.runner import dataset, family_mdp, run_dataset, summarise, wilson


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


class _Crash:
    name = "crash"

    def lower_bounds(self, *args):
        raise RuntimeError("planted")


class _NaN:
    name = "nan"

    def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
        return np.full(len(deltas), np.nan)


class _NoClaim:
    name = "no_claim"

    def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
        return np.full(len(deltas), -np.inf)


def test_failures_are_recorded_and_minus_infinity_is_a_valid_answer():
    rows = run_dataset("F3", 0, 0.0, 0, 50, 0, 200, [_Crash(), _NaN(), _NoClaim()])
    crash, nan, none = rows
    assert crash["failed"] and "planted" in crash["error"]
    assert nan["failed"] and nan["error"] == ""
    assert not none["failed"]  # -inf means "no claim", not a failure (preregistration §8)


def test_failures_count_as_no_claim_or_as_a_missing_claim():
    base = dict(family="F3", eps=0.5, n=50, method="m", seconds=0.0, cstar=1.0, value_range=10.0)
    rows = [dict(base, delta_true=-0.1, failed=True, **{"lb_0.05": float("nan")}),
            dict(base, delta_true=1.0, failed=False, **{"lb_0.05": 0.5})]
    (a,) = summarise(rows)
    (b,) = summarise(rows, failures="claim")
    assert a["failed"] == 1 and a["bmr"] == 0.0 and a["fir"] == 0.0 and a["certified"] == 0.5
    assert b["bmr"] == 0.5 and b["fir"] == 0.5 and b["certified"] == 1.0
    with pytest.raises(ValueError):
        summarise(rows, failures="drop")


def test_track_b_is_not_run_when_gamma_is_one(monkeypatch):
    from offcal import runner
    from offcal.families import f3
    from offcal.mdp import FiniteMDP
    from offcal.trackb import SPIBB

    m = f3()
    undiscounted = FiniteMDP(m.P, m.R, m.rho0, 1.0, 9)
    monkeypatch.setattr(runner, "family_mdp", lambda *a: (undiscounted, 0))
    rows = run_dataset("F3", 0, 0.0, 0, 50, 0, 200, [HCOPEStudentT(), SPIBB()])
    assert [r["method"] for r in rows] == ["hcope_t"]


def test_a_bound_equal_to_the_truth_is_not_a_miss():
    """The miss is L > Delta, strictly (preregistration §2)."""
    base = dict(family="F3", eps=0.5, n=50, method="m", seconds=0.0, cstar=1.0, value_range=10.0)
    rows = [dict(base, delta_true=0.5, **{"lb_0.05": 0.5}),
            dict(base, delta_true=0.5, **{"lb_0.05": 0.5 + 1e-12})]
    (s,) = summarise(rows)
    assert s["bmr"] == 0.5


def test_datasets_in_different_cells_are_independent_draws():
    """Seeds include eps, n and the replicate (preregistration §7.3): the dataset at n = 200 is
    not the one at n = 50 extended, and the same replicate in another eps cell is a new draw."""
    from offcal.runner import dataset

    small = dataset("F3", 2, 0.5, 0, 50, 0, 200)
    big = dataset("F3", 2, 0.5, 1, 200, 0, 200)
    other_eps = dataset("F3", 3, 0.75, 0, 50, 0, 200)
    again = dataset("F3", 2, 0.5, 0, 50, 0, 200)
    assert np.array_equal(small.states, again.states)
    assert not np.array_equal(big.states[:50], small.states)
    assert not np.array_equal(other_eps.states, small.states)


def test_rows_record_whether_the_certification_split_missed_the_candidates_support():
    few = run_dataset("F3", 5, 1.0, 0, 50, 0, 200, [HCOPEStudentT()])[0]
    many = run_dataset("F3", 0, 0.0, 3, 5000, 0, 200, [HCOPEStudentT()])[0]
    assert isinstance(few["cert_misses_support"], bool)
    assert many["cert_misses_support"] is False


def test_runner_serves_l1_with_fifty_draws_and_its_own_seeds():
    m0, d0 = family_mdp("L1", 0, 1000)
    m1, d1 = family_mdp("L1", 999, 1000)
    assert (d0, d1) == (0, 49) and m0.features.shape == (60, 4, 6)
    a = dataset("L1", 2, 0.5, 1, 200, 3, 1000)
    b = dataset("F1", 2, 0.5, 1, 200, 3, 1000)
    assert a.states.shape == b.states.shape and not np.array_equal(a.states, b.states)


def test_ablation_options_leave_the_main_study_unchanged_and_act_as_stated():
    from offcal.certifiers import ModelBootstrap

    methods = [HCOPEStudentT(), ModelBootstrap(n_boot=50)]
    base = run_dataset("F3", 3, 0.75, 1, 200, 4, 1000, methods)
    again = run_dataset("F3", 3, 0.75, 1, 200, 4, 1000, methods, split=True, gamma=None,
                        reward_noise=0.0)
    assert [r["lb_0.05"] for r in base] == [r["lb_0.05"] for r in again]
    noisy = run_dataset("F3", 3, 0.75, 1, 200, 4, 1000, methods, reward_noise=0.1)
    # model-based methods use the known reward function, so logged-reward noise cannot move them
    assert noisy[1]["lb_0.05"] == base[1]["lb_0.05"]
    assert noisy[0]["lb_0.05"] != base[0]["lb_0.05"]
    a = dataset("F3", 3, 0.75, 1, 200, 4, 1000)
    b = dataset("F3", 3, 0.75, 1, 200, 4, 1000, reward_noise=0.1)
    np.testing.assert_array_equal(a.states, b.states)
    assert np.std(b.rewards - a.rewards) == pytest.approx(0.1 * 1.0, rel=0.05)  # F3 range is 1
    g = run_dataset("F3", 3, 0.75, 1, 200, 4, 1000, methods, gamma=0.8)
    assert g[0]["cstar"] != base[0]["cstar"]
