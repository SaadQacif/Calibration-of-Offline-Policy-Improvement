"""The H2 operating characteristics quoted in PREREGISTRATION.md, section 3."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "h2_operating_characteristics.py"
_SPEC = importlib.util.spec_from_file_location("h2_oc", _PATH)
h2 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(h2)


@pytest.mark.parametrize("n", [1000, 4000, 24000])
def test_one_sided_rule_passes_an_exact_method_only_by_chance(n):
    supported, rejected = h2.probabilities(0.05, n, "v0.10")
    assert 0.015 < supported < 0.03 and 0.015 < rejected < 0.035


def test_equivalence_rule_at_and_away_from_delta():
    assert h2.probabilities(0.05, 24000, "equivalence")[0] > 0.99
    for p in (0.04, 0.06):  # at the margin neither verdict is likely
        s, r = h2.probabilities(p, 24000, "equivalence")
        assert s < 0.05 and r < 0.05
    assert h2.probabilities(0.03, 24000, "equivalence")[1] > 0.99
    assert h2.probabilities(0.07, 24000, "equivalence")[1] > 0.99


def test_misspecified_rule_is_one_sided_at_two_delta():
    assert h2.probabilities(0.09, 24000, "misspecified")[0] > 0.99
    assert h2.probabilities(0.11, 24000, "misspecified")[1] > 0.99
