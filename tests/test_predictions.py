"""The T2 scoring code on cells generated from the Gaussian model of Proposition 4."""

import numpy as np
import pytest
from scipy import stats

from offcal import predictions as P
from offcal.theory import ensemble_miss_rate


def rows_for_cell(rng, family, n, eps, kappa, lam, method, reps=1000):
    """Rows as the runner writes them: bounds at 0.05 and 0.2 from an ensemble mean and sd."""
    a = rng.normal(lam, 1.0, reps)
    sd = kappa * np.sqrt(rng.chisquare(9, reps) / 9)
    truth = rng.normal(0.0, 1.0, reps)
    mean = truth + a
    return [{"family": family, "n": n, "eps": eps, "method": method, "delta_true": t,
             "lb_0.05": m - stats.norm.ppf(0.95) * s, "lb_0.2": m - stats.norm.ppf(0.8) * s,
             "cert_misses_support": False} for t, m, s in zip(truth, mean, sd, strict=True)]


def test_scoring_recovers_kappa_lambda_and_the_predicted_rate():
    rng = np.random.default_rng(0)
    rows = rows_for_cell(rng, "F2", 200, 0.5, 0.95, 0.0, "ensemble_independent", reps=20000)
    (s,) = [P.cell_summary(rs) for rs in P.cells(rows, "ensemble_independent").values()]
    assert s["kappa"] == pytest.approx(0.95, abs=0.02) and abs(s["lam"]) < 0.03
    assert s["predicted"] == pytest.approx(ensemble_miss_rate(0.95, 0.0, 10, 0.05), abs=0.005)
    assert abs(s["bmr"] - s["predicted"]) < 4 * np.sqrt(s["predicted"] / 20000)


def test_only_scored_cells_are_used():
    rng = np.random.default_rng(1)
    rows = (rows_for_cell(rng, "F1", 50, 0.5, 0.95, 0.0, "ensemble_independent", 10)
            + rows_for_cell(rng, "F1", 200, 0.5, 0.95, 0.0, "ensemble_independent", 10))
    assert list(P.cells(rows, "ensemble_independent")) == [("F1", 200, 0.5)]


def test_statements_hold_when_the_theory_is_right_and_fail_when_it_is_not():
    rng = np.random.default_rng(2)
    rows = []
    for fam, ns in P.SCORED_N.items():
        for n in ns:
            for e, eps in enumerate(P.EPS):
                rows += rows_for_cell(rng, fam, n, eps, 0.97 - 0.01 * e, 0.02 * e,
                                      "ensemble_independent")
                rows += rows_for_cell(rng, fam, n, eps, 0.4, 0.0, "ensemble_shared")
    res = P.score(rows)
    assert res["statement1"]["verdict"] == "holds"
    assert res["statement2"]["verdict"] == "holds"
    assert res["statement3"]["verdict"] == "holds"  # lambda rises with eps here
    assert res["statement4"]["verdict"] == "holds"
    for r in rows:  # same rates for both variants: statement 4 must fail
        if r["method"] == "ensemble_shared":
            r["method"] = "unused"
    twin = [dict(r, method="ensemble_shared") for r in rows if r["method"] ==
            "ensemble_independent"]
    assert P.score(rows + twin)["statement4"]["verdict"] == "fails"
