"""Checks of each method against its published source (docs/anchors.md).

None of the published experiments for methods 1, 2, 4 and 5 is specified fully enough to rerun,
so these tests check what can be checked: the published formulas, written out here independently
of the implementation, and agreement with an independent reference implementation.
"""

import numpy as np
import pytest
from scipy import stats

from offcal.benchmark import make_problem
from offcal.certifiers import HCOPEStudentT, WISBootstrap, maurer_pontil_lower
from offcal.data import dataset_rng, sample_trajectories
from offcal.families import f3
from offcal.mdp import FiniteMDP, mixture_policy, uniform_policy


def thomas_theorem1(x, c, delta):
    """Thomas, Theocharous and Ghavamzadeh (2015), Theorem 1 in the linear-time form of their
    Remark 3, for non-negative X_i and thresholds c_i:
    mu >= (sum 1/c_i)^-1 [ sum A_i - 7 n ln(2/delta) / (3 (n - 1))
                          - sqrt( 2 ln(2/delta) / (n - 1) * (n sum A_i^2 - (sum A_i)^2) ) ],
    with A_i = min(X_i, c_i) / c_i."""
    c = np.broadcast_to(np.asarray(c, dtype=float), x.shape)
    n = x.size
    a = np.minimum(x, c) / c
    log = np.log(2.0 / delta)
    inner = a.sum() - 7 * n * log / (3 * (n - 1)) - np.sqrt(
        2 * log / (n - 1) * (n * (a**2).sum() - a.sum() ** 2))
    return inner / (1.0 / c).sum()


def thomas_eq7(x_pre, c, delta, n_post):
    """Their Eq. 7, the predicted bound used to choose c from D_pre."""
    y = np.minimum(x_pre, c)
    m = y.size
    log = np.log(2.0 / delta)
    var = (m * (y**2).sum() - y.sum() ** 2) / (m * (m - 1))
    return y.mean() - 7 * c * log / (3 * (n_post - 1)) - np.sqrt(2 * log / n_post * var)


@pytest.mark.parametrize("c", [1.0, 3.0, 50.0])
def test_single_threshold_theorem1_is_empirical_bernstein_on_scaled_clipped_values(c):
    x = np.random.default_rng(0).lognormal(0.0, 1.5, size=400)
    ours = c * maurer_pontil_lower(np.minimum(x, c) / c, 0.05)
    assert ours == pytest.approx(thomas_theorem1(x, c, 0.05), rel=1e-12)


@pytest.mark.parametrize("c", [1.0, 8.0])
def test_predicted_bound_matches_their_eq7(c):
    x = np.random.default_rng(1).lognormal(0.0, 1.0, size=60)
    ours = c * maurer_pontil_lower(np.minimum(x, c) / c, 0.05, m=1140)
    assert ours == pytest.approx(thomas_eq7(x, c, 0.05, 1140), rel=1e-12)


def test_theorem1_with_c_at_the_range_is_maurer_pontil():
    """Their remark that c_i = b_i recovers Maurer and Pontil's bound (their Thm. 11)."""
    x = np.random.default_rng(2).uniform(0, 4, size=300)
    assert thomas_theorem1(x, 4.0, 0.1) == pytest.approx(
        4.0 * maurer_pontil_lower(x / 4.0, 0.1), rel=1e-12)


def _small_problem():
    base = f3()
    m = FiniteMDP(base.P, base.R, base.rho0, base.gamma, 4)
    pi_b = uniform_policy(m)
    pi_c = mixture_policy(m, np.tile([1.0, 0.0], (m.n_states, 1)), 0.5)
    return m, pi_b, pi_c


def test_student_t_bound_matches_scipy():
    m, pi_b, pi_c = _small_problem()
    d = sample_trajectories(m, pi_b, 300, dataset_rng(3))
    pr = make_problem(m, pi_b)
    from offcal.ope import cumulative_weights

    w, g = cumulative_weights(d, pi_c)[:, -1], d.returns()
    for delta in (0.01, 0.05, 0.2):
        ref = stats.ttest_1samp(w * g - g, 0.0, alternative="greater").confidence_interval(
            1 - delta).low
        ours = HCOPEStudentT().lower_bounds(pr, d, d, pi_c, np.array([delta]), None)[0]
        assert ours == pytest.approx(ref, rel=1e-10)


def test_wis_bootstrap_agrees_with_scipy_percentile_bootstrap():
    """Same statistic, independent resampling: the two lower percentiles agree to within the
    Monte Carlo error of 2,000 resamples."""
    m, pi_b, pi_c = _small_problem()
    d = sample_trajectories(m, pi_b, 400, dataset_rng(4))
    pr = make_problem(m, pi_b)
    from offcal.ope import cumulative_weights

    w, g = cumulative_weights(d, pi_c)[:, -1], d.returns()

    def stat(idx):
        idx = idx.astype(int)
        return (w[idx] * g[idx]).sum() / w[idx].sum() - g[idx].mean()

    ref = stats.bootstrap((np.arange(d.n),), stat, method="percentile", confidence_level=0.90,
                          alternative="greater", n_resamples=20_000, vectorized=False,
                          random_state=np.random.default_rng(5)).confidence_interval.low
    ours = WISBootstrap().lower_bounds(pr, d, d, pi_c, np.array([0.10]), dataset_rng(6))[0]
    full = WISBootstrap(n_boot=20_000).lower_bounds(pr, d, d, pi_c, np.array([0.10]),
                                                    dataset_rng(7))[0]
    spread = np.std([WISBootstrap().lower_bounds(pr, d, d, pi_c, np.array([0.10]),
                                                 dataset_rng(8, k))[0] for k in range(20)])
    assert abs(ours - ref) < 4 * spread + 1e-12
    assert abs(full - ref) < 2 * spread + 1e-12


def test_bernstein_bound_uses_only_the_data_not_used_to_choose_c():
    """The clip level is chosen on the first 1/20 of the certification split and the bound is
    computed on the other 19/20 only (Thomas et al., 2015): changing the first 1/20 may change c
    but, at a fixed c, the bound must be the formula applied to the rest alone."""
    from offcal.benchmark import make_problem
    from offcal.certifiers import CLIP_GRID, HCOPEBernstein, _paired_terms, maurer_pontil_lower
    from offcal.data import dataset_rng, sample_trajectories
    from offcal.families import f3
    from offcal.mdp import uniform_policy

    m = f3()
    pi_b = uniform_policy(m)
    pr = make_problem(m, pi_b)
    d = sample_trajectories(m, pi_b, 400, dataset_rng(5))
    cert = d.split()[1]
    pi_c = np.tile([1.0, 0.0], (m.n_states, 1))
    lb = HCOPEBernstein().lower_bounds(pr, cert, d, pi_c, np.array([0.05]), dataset_rng(6))[0]
    w, g = _paired_terms(cert, pi_c)
    g = g - pr.return_lo
    b = pr.return_width
    k = int(np.ceil(w.size / 20))
    candidates = []
    for c in CLIP_GRID:
        x = np.minimum(w[k:], c) * g[k:] - g[k:]
        width = b * max(c, 1.0)
        candidates.append(-b + width * maurer_pontil_lower((x + b) / width, 0.05))
    assert np.isclose(lb, candidates, rtol=0, atol=1e-12).any()
    x_all = [np.minimum(w, c) * g - g for c in CLIP_GRID]
    with_all = [-b + b * max(c, 1.0) * maurer_pontil_lower((x + b) / (b * max(c, 1.0)), 0.05)
                for c, x in zip(CLIP_GRID, x_all, strict=True)]
    assert not np.isclose(lb, with_all, rtol=0, atol=1e-12).any()
