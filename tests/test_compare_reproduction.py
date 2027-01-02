"""Adversarial tests of scripts/compare_reproduction.py: a rerun that differs only in its timings
passes, and every counterexample found in review is rejected."""

import csv
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_reproduction as cr  # noqa: E402

from offcal import confirmatory as cf  # noqa: E402
from offcal.reproduce import file_digest  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "confirmatory_subset.csv"


def _fixture_rows() -> list[dict]:
    with open(FIXTURE, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [{k: r.get(k, "0.5" if k == "seconds" else "") for k in cf.FIELDS} for r in rows]


def _write(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cf.FIELDS))
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture
def part(tmp_path):
    """An original part with its record, and a rerun that differs only in its timings."""
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    rows = _fixture_rows()
    old = _write(tmp_path / "old" / "p.csv", rows)
    rec = (len(rows), file_digest(old), hashlib.sha256(old.read_bytes()).hexdigest())
    rerun = [dict(r, seconds="1.25") for r in rows]
    return tmp_path, old, rec, rerun


def _verify(tmp_path, old, rec, rows):
    new = _write(tmp_path / "new" / "p.csv", rows)
    return cr.verify_part(new, old, *rec)


def _first(rows, pred):
    return next(i for i, r in enumerate(rows) if pred(r))


def test_a_rerun_with_other_timings_passes(part):
    tmp_path, old, rec, rerun = part
    match, bad = _verify(tmp_path, old, rec, rerun)
    assert match and bad == []


def test_a_nan_bound_is_rejected(part):
    tmp_path, old, rec, rows = part
    rows[_first(rows, lambda r: r["failed"] == "False")]["lb_0.05"] = "nan"
    with pytest.raises(cr.VerificationError, match="bound at 0.05"):
        _verify(tmp_path, old, rec, rows)


def test_a_changed_coverage_statistic_is_rejected(part):
    tmp_path, old, rec, rows = part
    rows[0]["cstar"] = repr(float(rows[0]["cstar"]) * 1.01)
    _, bad = _verify(tmp_path, old, rec, rows)
    assert any("cstar differs" in b for b in bad)


def test_a_changed_coverage_class_is_rejected(part):
    tmp_path, old, rec, rows = part
    i = _first(rows, lambda r: float(r["cstar"]) < 10.0)
    rows[i]["cstar"] = "10.0"
    _, bad = _verify(tmp_path, old, rec, rows)
    assert any("low-coverage class differs" in b for b in bad)


def test_a_duplicate_row_is_rejected(part):
    tmp_path, old, rec, rows = part
    rows[1] = dict(rows[0])
    with pytest.raises(cr.VerificationError, match="duplicate row"):
        _verify(tmp_path, old, rec, rows)


def test_a_changed_value_range_is_rejected(part):
    tmp_path, old, rec, rows = part
    rows[0]["value_range"] = repr(float(rows[0]["value_range"]) * 1.001)
    _, bad = _verify(tmp_path, old, rec, rows)
    assert any("value_range differs" in b for b in bad)


def test_a_changed_draw_is_rejected(part):
    tmp_path, old, rec, rows = part
    rows[0]["draw"] = str(int(rows[0]["draw"]) + 1)
    _, bad = _verify(tmp_path, old, rec, rows)
    assert any("not the same datasets and methods" in b for b in bad)


def test_a_certification_reversed_near_zero_is_rejected(part):
    tmp_path, old, rec, rows = part
    # a bound just below zero moved just above it: within 1e-9 of the value range, so only the
    # decision check can see it, and the true improvement is far away, so the miss is unchanged
    i = _first(rows, lambda r: r["failed"] == "False" and float(r["delta_true"]) > 0.01)
    vr = float(rows[i]["value_range"])
    orig = [dict(r) for r in _fixture_rows()]
    orig[i]["lb_0.05"] = repr(-1e-12 * vr)
    old = _write(old, orig)
    rec = (len(orig), file_digest(old), hashlib.sha256(old.read_bytes()).hexdigest())
    rows = [dict(r, seconds="1.25") for r in orig]
    rows[i]["lb_0.05"] = repr(1e-12 * vr)
    _, bad = _verify(tmp_path, old, rec, rows)
    assert bad == [f"p.csv {tuple(rows[i][k] for k in cr.ID)}: certification at 0.05 differs"]


def test_a_reversed_miss_within_the_digest_precision_is_rejected(part):
    tmp_path, old, rec, rows = part
    i = _first(rows, lambda r: r["failed"] == "False")
    d = float(rows[i]["delta_true"])
    orig = [dict(r) for r in _fixture_rows()]
    orig[i]["lb_0.05"] = repr(d - abs(d) * 1e-12)
    old = _write(old, orig)
    rec = (len(orig), file_digest(old), hashlib.sha256(old.read_bytes()).hexdigest())
    rows = [dict(r, seconds="1.25") for r in orig]
    rows[i]["lb_0.05"] = repr(d + abs(d) * 1e-12)
    match, bad = _verify(tmp_path, old, rec, rows)
    assert match  # nine significant digits cannot tell the two apart
    assert any("miss at 0.05 differs" in b for b in bad)


def test_a_directory_compared_with_itself_is_rejected(part):
    tmp_path, old, rec, rows = part
    with pytest.raises(cr.VerificationError, match="overlap"):
        cr.check_directories(tmp_path / "old", tmp_path / "old")
    with pytest.raises(cr.VerificationError, match="overlap"):
        cr.check_directories(tmp_path, tmp_path / "old")
    with pytest.raises(cr.VerificationError, match="is the original file"):
        cr.verify_part(old, old, *rec)


def test_a_byte_for_byte_copy_is_not_a_rerun(part):
    tmp_path, old, rec, _ = part
    copy = tmp_path / "new" / "p.csv"
    copy.write_bytes(old.read_bytes())
    with pytest.raises(cr.VerificationError, match="copy of the original"):
        cr.verify_part(copy, old, *rec)


def test_a_tampered_original_is_rejected(part):
    tmp_path, old, rec, rerun = part
    text = old.read_text().replace("hcope_eb", "hcope_EB", 1)
    old.write_text(text)
    with pytest.raises(cr.VerificationError, match="not the original file"):
        _verify(tmp_path, old, rec, rerun)


def test_a_missing_row_or_a_changed_header_is_rejected(part):
    tmp_path, old, rec, rows = part
    with pytest.raises(cr.VerificationError, match="rows, the record says"):
        _verify(tmp_path, old, rec, rows[:-1])
    new = tmp_path / "new" / "p.csv"
    with open(new, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[*cf.FIELDS, "extra"])
        w.writeheader()
        w.writerows([dict(r, extra="1") for r in rows])
    with pytest.raises(cr.VerificationError, match="header"):
        cr.verify_part(new, old, *rec)


def test_a_changed_failure_flag_is_rejected(part):
    tmp_path, old, rec, rows = part
    rows[0]["failed"] = "True"
    _, bad = _verify(tmp_path, old, rec, rows)
    assert any("failed differs" in b for b in bad)


def test_the_record_lists_every_part_with_both_digests():
    rec = cr.recorded()
    assert len(rec) == 42
    assert all(n > 0 and len(c) == 64 and len(r) == 64 for n, c, r in rec.values())
