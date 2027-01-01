import numpy as np
import pytest

from offcal import suite
from offcal.certifiers import HCOPEStudentT
from offcal.families import f2


def test_fingerprint_is_stable_and_sensitive():
    v = suite.suite_version()
    assert v == suite.suite_version()
    assert v.startswith(f"{suite.PROTOCOL}-") and len(v.split("-")[1]) == 12
    base = suite._mdp_bytes(f2())
    mdp = f2()
    P = np.array(mdp.P)
    P[0, 0] = np.roll(P[0, 0], 1)  # move one transition's mass
    changed = type(mdp)(P, mdp.R, mdp.rho0, mdp.gamma, mdp.horizon, mdp.valid)
    assert suite._mdp_bytes(changed) != base


def test_canonical_ignores_last_bits_and_signed_zero():
    assert suite._canonical(np.array([0.1 + 1e-15, -0.0])) == suite._canonical(
        np.array([0.1, 0.0]))


def test_evaluate_rows_match_the_runner_and_carry_the_version():
    rows = suite.evaluate(HCOPEStudentT(), families=["F3"], eps_index=[5], n_index=[0], reps=3)
    assert len(rows) == 3
    assert {r["suite_version"] for r in rows} == {suite.suite_version()}
    assert all(f"lb_{d:g}" in rows[0] for d in suite.CURVE_DELTAS)
    rep = suite.report(rows)
    assert rep["datasets"] == 3 and len(rep["cells"]) == 1
    assert len(rep["curve"]) == len(suite.CURVE_DELTAS)


def test_report_refuses_mixed_versions():
    rows = suite.evaluate(HCOPEStudentT(), families=["F3"], eps_index=[5], n_index=[0], reps=2)
    rows[1] = dict(rows[1], suite_version="0-000000000000")
    with pytest.raises(ValueError, match="different suite versions"):
        suite.report(rows)


def test_suite_refuses_unknown_and_mixed_families():
    with pytest.raises(ValueError, match="unknown family"):
        suite.evaluate(HCOPEStudentT(), families=["G9"], reps=1)
    with pytest.raises(ValueError, match="separate suites"):
        suite.evaluate(HCOPEStudentT(), families=["F1", "G2"], reps=1)


def test_curve_counts_misses_per_delta():
    rows = [{"family": "F1", "delta_true": 0.0, "lb_0.01": -1.0, "lb_0.5": 1.0, "failed": False},
            {"family": "F1", "delta_true": 0.0, "lb_0.01": 1.0, "lb_0.5": 1.0, "failed": True}]
    curve = suite.calibration_curve(rows, deltas=(0.01, 0.5))
    assert [c["bmr"] for c in curve] == [0.0, 0.5]


def test_plugin_example_is_uncalibrated():
    import importlib.util
    spec = importlib.util.spec_from_file_location("plugin", "examples/plugin_certifier.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = suite.evaluate(module.PlugIn(), families=["F2"], eps_index=[2], n_index=[1], reps=40)
    curve = suite.calibration_curve(rows, by=None)
    rates = [c["bmr"] for c in curve]
    assert len(set(rates)) == 1  # the same "bound" at every delta
    assert rates[0] > 0.2


def test_position_reproduces_the_study_rows():
    from offcal.certifiers import track_a_methods
    from offcal.runner import DELTAS, run_dataset

    methods = track_a_methods()
    k = next(i for i, m in enumerate(methods) if m.name.startswith("model_bootstrap"))
    study = run_dataset("F3", 3, suite.EPS_GRID[3], 1, suite.N_GRID[1], 7, 1000, methods)
    (mine,) = suite._job((methods[k], "F3", 3, 1, 1000, 7, DELTAS, k))
    theirs = study[k]
    assert all(mine[f"lb_{d:g}"] == theirs[f"lb_{d:g}"] for d in DELTAS)


class _WrongShape:
    name = "wrong_shape"

    def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
        return np.zeros(len(deltas) + 1)


class _NotNested:
    name = "not_nested"

    def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
        return -np.arange(len(deltas), dtype=float)  # falls as delta grows


def test_malformed_output_is_a_failure_of_that_dataset():
    rows = suite.evaluate(_WrongShape(), families=["F3"], eps_index=[5], n_index=[0], reps=2)
    assert len(rows) == 2 and all(r["failed"] and "shape" in r["error"] for r in rows)
    assert suite.report(rows)["failures"] == 2


def test_non_nested_bounds_are_flagged():
    rows = suite.evaluate(_NotNested(), families=["F3"], eps_index=[5], n_index=[0], reps=2)
    assert not any(r["nested"] for r in rows) and suite.report(rows)["non_nested"] == 2
    ok = suite.evaluate(HCOPEStudentT(), families=["F3"], eps_index=[5], n_index=[0], reps=2)
    assert all(r["nested"] for r in ok)


@pytest.mark.parametrize("kw", [{"reps": 0}, {"reps": 120}, {"reps": 2.0}, {"eps_index": [6]},
                                {"n_index": [-1]}, {"deltas": (0.0, 0.5)}, {"deltas": (0.1, 0.1)},
                                {"deltas": ()}])
def test_invalid_arguments_are_refused(kw):
    args = {"families": ["F3"], "eps_index": [5], "n_index": [0], "reps": 2} | kw
    with pytest.raises(ValueError):
        suite.evaluate(HCOPEStudentT(), **args)
