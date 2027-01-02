"""The paper's sources are consistent: every macro it uses is defined by a generated file, every
generated file it inputs exists, and the numbers generated from the numerical verification agree
with results/numerical_verification.md."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def _defined() -> dict[str, str]:
    out = {}
    for f in (PAPER / "generated").glob("*.tex"):
        for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", f.read_text(), re.M):
            out[m.group(1)] = m.group(2)
    return out


def test_every_input_exists():
    src = (PAPER / "main.tex").read_text()
    for name in re.findall(r"\\input\{([^}]+)\}", src):
        assert (PAPER / f"{name}").exists() or (PAPER / f"{name}.tex").exists(), name


def test_every_generated_macro_used_is_defined():
    src = (PAPER / "main.tex").read_text()
    defined = _defined()
    own = set(re.findall(r"\\(?:newcommand|renewcommand|DeclareMathOperator)\*?\{\\(\w+)\}", src))
    prefixes = ("conf", "ph", "nv")
    used = {m for m in re.findall(r"\\([a-zA-Z]+)", src) if m.startswith(prefixes)}
    missing = sorted(m for m in used if m not in defined and m not in own
                     and m not in {"phantom"})
    assert not missing, missing


def test_numerical_macros_match_the_verification_report():
    d = _defined()
    report = (ROOT / "results" / "numerical_verification.md").read_text()
    assert f"differ from the exact ones: {d['nvchanged']}." in report
    assert f"upper confidence bound on the cell's q is {d['nvqcell']}" in report
    shared = re.search(r"\| ensemble_shared \| ([\d,]+) \| ([\d,]+) \| [\d,]+ \| [\d,]+ \| "
                       r"([\d,]+) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \|", report)
    assert shared
    rec_cert, ex_cert, rec_fc, ex_fc = (int(shared.group(i).replace(",", ""))
                                        for i in (3, 4, 5, 6))
    assert int(d["nvroundcertShared"]) == rec_cert - ex_cert
    assert int(d["nvroundfcShared"]) == rec_fc - ex_fc
