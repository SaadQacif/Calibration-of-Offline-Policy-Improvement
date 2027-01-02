"""scripts/compare_reproduction.py accepts a rerun that differs only in timings and rejects one
whose bounds, truths or decisions differ."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_reproduction as cr  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "confirmatory_subset.csv"


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _rows() -> list[dict]:
    with open(FIXTURE, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r.setdefault("seconds", "1.0")
    return rows


def test_timings_alone_do_not_count_as_a_difference(tmp_path):
    rows = _rows()
    _write(tmp_path / "old.csv", rows)
    for r in rows:
        r["seconds"] = "2.5"
    _write(tmp_path / "new.csv", rows)
    assert cr.compare_rows(tmp_path / "new.csv", tmp_path / "old.csv") == []


def test_a_changed_bound_or_decision_is_reported(tmp_path):
    rows = _rows()
    _write(tmp_path / "old.csv", rows)
    i = next(k for k, r in enumerate(rows) if r["failed"] == "False"
             and float(r["lb_0.05"]) < float(r["delta_true"]))
    vr = float(rows[i]["value_range"])
    rows[i]["lb_0.05"] = repr(float(rows[i]["delta_true"]) + 1e-3 * vr)  # now a miss
    _write(tmp_path / "new.csv", rows)
    bad = cr.compare_rows(tmp_path / "new.csv", tmp_path / "old.csv")
    assert any("bound at 0.05 differs" in b for b in bad)
    assert any("miss at 0.05 differs" in b for b in bad)


def test_the_record_lists_a_canonical_digest_for_every_part():
    assert len(cr.recorded_digests()) == 42
