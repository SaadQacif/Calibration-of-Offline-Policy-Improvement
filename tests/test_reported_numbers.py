"""Every confirmatory number quoted in the README and docs comes from the generated results.

A number with three or more decimals in the README's confirmatory section or in
docs/confirmatory_study.md must equal, at its own precision, a number printed by
scripts/confirmatory_report.py (results/confirmatory.md) or by scripts/confirmatory_paper.py
(results/paper_numbers/confirmatory.json). This catches a number typed by hand that matches no
computed result.
"""

import re
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"(?<![\w.])\d+\.\d{3,}(?![\w.])")


def _numbers(text: str) -> list[str]:
    return NUMBER.findall(text)


def _sources() -> list[Decimal]:
    text = (ROOT / "results/confirmatory.md").read_text()
    text += (ROOT / "results/paper_numbers/confirmatory.json").read_text()
    text += (ROOT / "results/posthoc.md").read_text()
    text += (ROOT / "results/paper_numbers/posthoc.json").read_text()
    return [Decimal(x) for x in _numbers(text)]


def _matches(x: str, pool: list[Decimal]) -> bool:
    d = Decimal(x)
    q = Decimal(1).scaleb(d.as_tuple().exponent)
    return any(y.as_tuple().exponent <= d.as_tuple().exponent
               and y.quantize(q, rounding=ROUND_HALF_EVEN) == d for y in pool)


def _readme_section() -> str:
    s = (ROOT / "README.md").read_text()
    return s[s.index("## Confirmatory results"):s.index("## Development-phase investigations")]


def test_quoted_numbers_come_from_generated_results():
    pool = _sources()
    texts = {"README.md": _readme_section(),
             "docs/confirmatory_study.md": (ROOT / "docs/confirmatory_study.md").read_text()}
    assert all(len(_numbers(t)) >= 10 for t in texts.values())
    unmatched = {name: [x for x in _numbers(t) if not _matches(x, pool)]
                 for name, t in texts.items()}
    assert unmatched == {"README.md": [], "docs/confirmatory_study.md": []}


def test_the_check_catches_a_typed_number():
    assert not _matches("0.0517", _sources())
