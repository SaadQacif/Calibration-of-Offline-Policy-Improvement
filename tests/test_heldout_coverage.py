"""Regression test for the held-out coverage table (scripts/heldout_coverage.py). Recomputes the
deterministic families in full and a sample of the random draws. No certification code."""

import json
from pathlib import Path

import numpy as np
import pytest

from offcal.coverage import cell_coverage, optimal_policy, reference_policy
from offcal.heldout import g2, g3, g4, g4_reference_policy, g5, g6, g7
from offcal.tictactoe import tictactoe_mdp

TABLE = json.loads((Path(__file__).parent / "fixtures" / "heldout_coverage.json").read_text())
EPS = TABLE["eps_grid"] + TABLE["extension"]


def row(mdp, pi_ref=None):
    if pi_ref is None:
        pi_ref, _ = reference_policy(mdp)
    pi_star = optimal_policy(mdp)
    return [cell_coverage(mdp, pi_ref, e, pi_star) for e in EPS]


@pytest.mark.parametrize("name, make", [("G1", tictactoe_mdp), ("G2", g2), ("G5", g5),
                                        ("G7", g7)])
def test_deterministic_families(name, make):
    np.testing.assert_allclose(row(make()), TABLE["families"][name]["cstar"][0], rtol=1e-8)


@pytest.mark.parametrize("name, make, draws", [("G3", g3, (0, 17, 49)), ("G6", g6, (0, 31)),
                                               ("G4", g4, (0, 1, 500, 999))])
def test_random_family_draws(name, make, draws):
    for i in draws:
        pi_ref = g4_reference_policy(i) if name == "G4" else None
        np.testing.assert_allclose(row(make(i), pi_ref), TABLE["families"][name]["cstar"][i],
                                   rtol=1e-8)


def test_g4_behaviour_policy_does_not_depend_on_the_transitions():
    """Proposition 2 needs the logged actions to carry no information about the transitions, so
    G4's reference policy depends on the draw's seed only, never on its kernel: it is the same in
    the three arms of H2, whose kernels differ, and it is not the softmax reference policy."""
    for i in (0, 7, 999):
        pi = g4_reference_policy(i)
        np.testing.assert_array_equal(pi, g4_reference_policy(i))
        np.testing.assert_allclose(pi.sum(axis=1), 1.0)
        for a in (0.1, 10.0):
            assert not np.allclose(g4(i).P, g4(i, alpha0=a).P)  # the arms' kernels differ
        assert not np.allclose(pi, reference_policy(g4(i))[0])


def test_g4_low_coverage_set_uses_the_draws_the_datasets_use():
    """Replicate r of the cell (eps index i, n index j) uses draw 1000 (4 i + j) + r."""
    f = TABLE["families"]["G4"]
    by = np.array(f["cstar_by_dataset"])
    assert by.shape == (6, 4, 1000)
    assert f["low_coverage_datasets"] == int((by >= 10).sum())
    for i, j, r in ((0, 0, 0), (1, 3, 999), (5, 2, 17)):
        d = 1000 * (4 * i + j) + r
        m = g4(d)
        assert by[i, j, r] == pytest.approx(
            cell_coverage(m, g4_reference_policy(d), TABLE["eps_grid"][i], optimal_policy(m)),
            rel=1e-8)


def test_low_coverage_counts_follow_the_preregistered_rule():
    base = [EPS.index(e) for e in TABLE["eps_grid"]]
    for name, f in TABLE["families"].items():
        if name == "G4":  # counted dataset by dataset, above
            continue
        c = np.array(f["cstar"])
        count = 4 * f["datasets_per_draw"] * int((c[:, base] >= 10).sum())
        assert f["extended"] == (count < 2000)
        if f["extended"]:
            count = 4 * f["datasets_per_draw"] * int((c >= 10).sum())
        assert count == f["low_coverage_datasets"]
        assert f["in_h1"] == (count >= 2000)
        assert f["draws"] * f["datasets_per_draw"] == 1000
    assert TABLE["families"]["G4"]["in_h1"]
    assert all(f["in_h1"] for f in TABLE["families"].values())
    assert sum(f["in_h1"] for f in TABLE["families"].values()) == 7


def test_no_certification_code_in_held_out_modules():
    """Held-out code may import exact and coverage routines but no certification method."""
    import ast

    root = Path(__file__).resolve().parents[1]
    for path in ("src/offcal/heldout.py", "src/offcal/tictactoe.py", "scripts/heldout_coverage.py",
                 "tests/test_heldout.py", "tests/test_tictactoe.py",
                 "tests/test_heldout_coverage.py"):
        for node in ast.walk(ast.parse((root / path).read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            assert not any("posterior" in n for n in names), (path, names)
