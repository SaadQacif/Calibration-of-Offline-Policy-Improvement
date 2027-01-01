"""Checks of the post hoc metrics in scripts/posthoc_analyses.py: the loss from false
certification, the paired tests under heterogeneity and the recovery of the ensemble spread."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import posthoc_analyses as ph  # noqa: E402

from offcal import confirmatory as cf  # noqa: E402
from offcal.benchmark import candidate_policy, make_problem  # noqa: E402
from offcal.certifiers import EnsembleLCB  # noqa: E402
from offcal.coverage import behaviour_policy  # noqa: E402
from offcal.data import dataset_rng, sample_trajectories  # noqa: E402


def test_loss_counts_only_certified_losses_and_uses_the_exact_sign():
    vr = np.full(6, 2.0)
    d = np.array([-0.4, -0.2, 1e-12, 0.5, -0.6, 0.0])
    lb = np.array([0.1, -0.1, 0.2, 0.3, 0.05, 0.01])
    # certified: rows 0, 2, 3, 4, 5; losses max(-d, 0) / vr = 0.2, 0, 0, 0.3, 0
    assert ph.loss(lb, d, vr) == pytest.approx((0.2 + 0.3) / 6)
    # a certified candidate with a positive improvement inside the rounding tolerance adds
    # nothing, where the earlier where(cert & d <= 1e-9 vr, -d / vr) form added a negative term
    assert ph.loss(np.array([1.0]), np.array([1e-12]), np.array([1.0])) == 0.0


def test_decision_metrics_report_exact_and_tolerance_based_false_certification():
    c = {"lb0.05": np.array([0.1, 0.1, 1e-16, -1.0]), "delta": np.array([0.0, 5e-10, -1.0, -1.0]),
         "vr": np.ones(4)}
    s = ph.decision_metrics(c)
    assert (s["fc"], s["fc_exact"], s["cert_rounding"]) == (3, 2, 1)


def _heterogeneous_null(rng, n):
    """Independent datasets whose paired miss probabilities differ from dataset to dataset but
    are equal on average: half the datasets favour a, half favour b, by different amounts."""
    pa = rng.uniform(0.1, 0.3, n)
    pb = np.where(np.arange(n) % 2 == 0, pa + 0.1, pa - 0.1)  # n even: equal averages
    return pa, pb


def test_mean_difference_test_keeps_its_level_under_a_heterogeneous_null():
    rng = np.random.default_rng(0)
    n, reps = 2000, 2000
    pa, pb = _heterogeneous_null(rng, n)
    assert abs(pa.mean() - pb.mean()) < 1e-12
    rejections = 0
    for _ in range(reps):
        a, b = rng.uniform(size=n) < pa, rng.uniform(size=n) < pb
        rejections += ph.mean_difference_p(a, b) <= 0.05
    assert rejections / reps <= 0.05


def test_mean_difference_test_detects_a_real_average_difference():
    rng = np.random.default_rng(1)
    n = 24_000
    a = rng.uniform(size=n) < 0.08
    b = rng.uniform(size=n) < 0.05
    assert ph.mean_difference_p(a, b) < 1e-6


def test_mcnemar_is_exact_for_the_sharp_null_with_heterogeneous_rates():
    rng = np.random.default_rng(2)
    n, reps = 500, 4000
    p = rng.uniform(0.0, 0.5, n)  # equal on every dataset, different across datasets
    ps = np.array([ph.mcnemar(rng.uniform(size=n) < p, rng.uniform(size=n) < p)[2]
                   for _ in range(reps)])
    assert np.mean(ps <= 0.05) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps)


def test_holm_adjustment():
    adj = ph.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_spread_is_recovered_exactly_from_two_recorded_levels():
    env = cf.environment("SG4", 3, 0, 1)
    pi_b = behaviour_policy(env.pi_ref, env.mdp, cf.EPS_GRID[3])
    data = sample_trajectories(env.mdp, pi_b, cf.N_GRID[0], dataset_rng(7, 3, 0, 1))
    problem = make_problem(env.mdp, pi_b)
    train, cert = data.split(0.5)
    pi_c = candidate_policy(problem, train)
    deltas = np.array([0.01, 0.05, 0.1, 0.2])
    lb = EnsembleLCB().lower_bounds(problem, cert, data, pi_c, deltas, np.random.default_rng(4))
    c = {f"lb{d:g}": np.array([x]) for d, x in zip(deltas, lb, strict=True)}
    s = ph.spread(c)[0]
    mean = lb[3] + norm.ppf(0.80) * s
    assert lb == pytest.approx(mean - norm.ppf(1 - deltas) * s, abs=1e-12)
    assert s > 0
