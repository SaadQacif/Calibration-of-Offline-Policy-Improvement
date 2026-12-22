import json
import math
from pathlib import Path

import numpy as np
import pytest

from offcal.coverage import (
    behaviour_policy,
    cell_coverage,
    optimal_policy,
    reference_policy,
    softmax_policy,
)
from offcal.exact import optimal_q_infinite, policy_value
from offcal.families import f1, f2, f3
from offcal.mdp import FiniteMDP, uniform_policy

from .conftest import random_mdp

FIXTURE = Path(__file__).parent / "fixtures" / "coverage_table.json"


def test_softmax_limits_and_invalid_actions():
    m = random_mdp(2, invalid_frac=0.4)
    q = optimal_q_infinite(m)
    cold = softmax_policy(m, q, 1e-9)
    np.testing.assert_allclose(cold, optimal_policy(m), atol=1e-12)
    hot = softmax_policy(m, q, 1e9)
    np.testing.assert_allclose(hot, uniform_policy(m), atol=1e-6)
    assert np.all(softmax_policy(m, q, 0.3)[~m.valid] == 0)
    with pytest.raises(ValueError):
        softmax_policy(m, q, 0.0)


@pytest.mark.parametrize("make", [lambda: f1(0), f2, f3, lambda: random_mdp(5, invalid_frac=0.3)])
def test_reference_policy_hits_the_halfway_value(make):
    m = make()
    pi_ref, temperature = reference_policy(m)
    j_star = policy_value(m, optimal_policy(m))
    j_unif = policy_value(m, uniform_policy(m))
    assert 0 < temperature < math.inf
    assert abs(policy_value(m, pi_ref) - (j_unif + 0.5 * (j_star - j_unif))) <= 1e-9 * (
        j_star - j_unif)
    pi_q, _ = reference_policy(m, frac=0.25)
    assert policy_value(m, pi_q) < policy_value(m, pi_ref)


def test_reference_policy_degenerate_mdp_returns_uniform():
    # every action does the same thing, so pi_star and uniform have the same value
    m = FiniteMDP(np.ones((2, 3, 2)) / 2, np.ones((2, 3)), np.array([1.0, 0.0]), 0.9, 5)
    pi, t = reference_policy(m)
    np.testing.assert_allclose(pi, uniform_policy(m))
    assert t == math.inf
    with pytest.raises(ValueError):
        reference_policy(m, frac=1.0)


def test_behaviour_mixture_and_coverage_limits():
    m = f3()
    pi_ref, _ = reference_policy(m)
    np.testing.assert_allclose(behaviour_policy(pi_ref, m, 0.0), pi_ref)
    np.testing.assert_allclose(behaviour_policy(pi_ref, m, 1.0), uniform_policy(m))
    assert cell_coverage(m, optimal_policy(m), 0.0) == pytest.approx(1.0)  # pi_b = pi_star


def test_coverage_table_matches_fixture():
    """Regression check of the committed table (regenerate with scripts/coverage_table.py)."""
    table = json.loads(FIXTURE.read_text())
    grid = table["eps_grid"]
    for name, make in (("F2", f2), ("F3", f3)):
        m = make()
        pi_ref, t = reference_policy(m)
        pi_star = optimal_policy(m)
        assert t == pytest.approx(table["families"][name]["temperature"], rel=1e-9)
        got = [cell_coverage(m, pi_ref, e, pi_star) for e in grid]
        np.testing.assert_allclose(got, table["families"][name]["cstar"], rtol=1e-7)
    for seed in range(0, 50, 7):
        m = f1(seed)
        pi_ref, _ = reference_policy(m)
        pi_star = optimal_policy(m)
        got = [cell_coverage(m, pi_ref, e, pi_star) for e in grid]
        np.testing.assert_allclose(got, table["families"]["F1"]["cstar"][seed], rtol=1e-7)


def test_every_development_family_has_enough_low_coverage_data():
    """Preregistration §3: each family needs at least 2,000 datasets with C* >= 10, counted
    over the n grid (4 values) with R = 1,000 datasets per cell. For F1 each cell's datasets are
    spread evenly over 50 MDP draws, so a draw contributes 20 datasets per cell."""
    table = json.loads(FIXTURE.read_text())
    n_values, R = 4, 1000
    for name in ("F2", "F3"):
        cells = sum(c >= 10 for c in table["families"][name]["cstar"])
        assert cells * n_values * R >= 2000
    f1_rows = np.array(table["families"]["F1"]["cstar"])
    per_draw = R // f1_rows.shape[0]
    assert int((f1_rows >= 10).sum()) * per_draw * n_values >= 2000
