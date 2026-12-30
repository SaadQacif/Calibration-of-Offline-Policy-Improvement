"""scripts/confirmatory_report.py: the counting and the classification rules."""

import importlib.util
from pathlib import Path

import pytest
from scipy import stats

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "confirmatory_report.py"
_SPEC = importlib.util.spec_from_file_location("conf_report", _PATH)
rep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rep)


def _row(lb, truth, failed=False, vr=1.0):
    return {"lb_0.05": lb, "delta_true": truth, "failed": failed, "value_range": vr,
            "eps": 0.0, "n": 50.0, "replicate": 0.0}


def test_a_bound_equal_to_the_truth_is_not_a_miss_and_failures_follow_the_convention():
    assert not rep.miss(_row(0.3, 0.3))
    assert rep.miss(_row(0.3 + 1e-12, 0.3))
    assert not rep.miss(_row(float("nan"), 0.3, failed=True))
    assert rep.miss(_row(float("nan"), 0.3, failed=True), "claim")
    assert rep.cert(_row(1e-12, 0.3)) and not rep.cert(_row(0.0, 0.3))


def test_clopper_pearson_matches_the_beta_quantiles():
    lo, hi = rep.cp(37, 400)
    assert lo == pytest.approx(stats.beta.ppf(0.025, 37, 364))
    assert hi == pytest.approx(stats.beta.ppf(0.975, 38, 363))
    assert rep.cp(0, 10)[0] == 0.0 and rep.cp(10, 10)[1] == 1.0


def test_power_counts_only_clear_improvements():
    rows = [_row(0.2, 0.5), _row(-1.0, 0.5), _row(0.01, 0.05)]
    assert rep.power(rows) == 0.5
