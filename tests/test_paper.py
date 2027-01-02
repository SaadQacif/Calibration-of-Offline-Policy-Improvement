"""The paper (paper/main.pdf) quotes the computed numbers.

The repository holds the paper as a PDF, so these tests read the text that pdftotext (Poppler)
extracts from it. results/paper_numbers/ holds the numbers that the scripts compute for the paper,
and quoted.txt there names the ones that it quotes. Spaces and LaTeX commands are left out of the
comparison, because the text of a PDF does not keep them.
"""

import json
import re
import shutil
import subprocess
import unicodedata
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "results" / "paper_numbers"
needs_pdftotext = pytest.mark.skipif(shutil.which("pdftotext") is None,
                                     reason="needs pdftotext from Poppler")


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.replace(r"\times", "×")).replace("−", "-")
    return re.sub(r"\\[a-zA-Z]+|[$\\{}_^,\s]", "", text)


@cache
def _paper() -> str:
    out = subprocess.run(["pdftotext", "-raw", str(ROOT / "paper" / "main.pdf"), "-"],
                         capture_output=True, text=True, check=True)
    return _plain(out.stdout)


def _computed() -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(NUMBERS.glob("*.json")):
        out |= {k: str(v) for k, v in json.loads(f.read_text()).items()}
    return out


@needs_pdftotext
def test_every_quoted_number_is_the_computed_one():
    computed = _computed()
    names = (NUMBERS / "quoted.txt").read_text().split()
    assert len(names) == len(set(names)) > 100
    assert [n for n in names if _plain(computed[n]) not in _paper()] == []


@needs_pdftotext
def test_the_table_of_decisions_is_the_recomputed_one():
    report = (ROOT / "results" / "independent_recomputation.md").read_text()
    rows = re.findall(r"^\| I[IVab-]*, (G\S+), [^|]*\| (\S+ \[\S+ \S+\]) \(\d+ of (\d+)\)", report,
                      re.M)
    assert len(rows) == 11
    for arm, rate, size in rows:
        assert _plain(f"{arm} {size} {rate}") in _paper(), (arm, rate, size)


def test_numerical_numbers_match_the_verification_report():
    d = json.loads((NUMBERS / "numerical.json").read_text())
    report = (ROOT / "results" / "numerical_verification.md").read_text()
    assert f"levels, {d['nvchanged']} differ from the indicator against the exact" in report
    assert f"upper confidence bound on the cell's q is {d['nvqcell']}" in report
    line = next(x for x in report.splitlines() if x.startswith("| ensemble_shared |"))
    cells = [int(c.replace(",", "")) for c in line.strip("| ").split(" | ")[1:]]
    rec_cert, ex_cert, rec_fc, ex_fc = cells[7], cells[8], cells[9], cells[10]
    assert int(d["nvroundcertShared"]) == rec_cert - ex_cert
    assert int(d["nvroundfcShared"]) == rec_fc - ex_fc
