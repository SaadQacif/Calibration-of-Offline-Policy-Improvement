"""offcal.parts: the same rows as the scripts that define each part, and resumption."""

import sys
from pathlib import Path

import numpy as np
import pytest

from offcal.parts import (
    PARTS,
    REMAINING,
    Part,
    check_done,
    done_jobs,
    expected_methods,
    run_job,
    run_part,
)
from offcal.reproduce import file_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _same(a, b):
    assert [r["method"] for r in a] == [r["method"] for r in b]
    for x, y in zip(a, b, strict=True):
        for k in x:
            if k != "seconds":
                assert x[k] == y[k] or (isinstance(x[k], float) and np.isnan(x[k])
                                        and np.isnan(y[k])), k


def test_parts_give_the_rows_of_the_scripts_that_define_them():
    import ablation_study
    import dev_study
    import extension_study

    _same(run_job(PARTS["dev_F2_e3"], (3, 0, 11)), dev_study._job(("F2", 3, 0, 1000, 11)))
    _same(run_job(PARTS["ext_robust_uniform_F3"], (2, 1, 4)),
          extension_study._job(("robust_uniform", "F3", 2, 1, 1000, 4)))
    for a in ("noise", "alpha10", "reuse", "gamma0.8"):
        _same(run_job(PARTS[f"abl_{a}_F1"], (1, 0, 25)),
              ablation_study._job((a, "F1", 1, 0, 25)))


def test_every_remaining_part_exists_and_covers_its_grid():
    assert all(name in PARTS for name in REMAINING)
    assert len(PARTS["dev_L1_e1"].jobs()) == 4000
    assert len(PARTS["ext_ensemble_calibrated_F1"].jobs()) == 6 * 4 * 200
    assert len(PARTS["abl_gamma0.8_F2"].jobs()) == 6 * 4 * 200


def test_a_cut_off_run_resumes_to_the_same_file(tmp_path):
    part = Part("tiny", "F3", (5,), (0, 1, 2, 3), "is_methods")
    ref = tmp_path / "ref"
    assert run_part(part, ref, log=lambda s: None)
    path = tmp_path / "cut" / "tiny.csv"
    path.parent.mkdir()
    text = (ref / "tiny.csv").read_text()
    lines = text.splitlines(keepends=True)
    path.write_text("".join(lines[:5]) + lines[5][:20])  # header, a few rows, a torn line
    assert len(done_jobs(path, expected_methods(part))) <= 2
    assert run_part(part, path.parent, log=lambda s: None)
    assert file_digest(path) == file_digest(ref / "tiny.csv")
    assert (path.parent / "tiny.done").read_text().strip() == f"canonical:{file_digest(path)}"


def test_deadline_stops_with_finished_datasets_saved(tmp_path):
    part = Part("tiny", "F3", (5,), (0, 1, 2), "is_methods")
    assert not run_part(part, tmp_path, deadline=0.0, log=lambda s: None)
    assert len(done_jobs(tmp_path / "tiny.csv", expected_methods(part))) == 1
    assert run_part(part, tmp_path, log=lambda s: None)


def test_workers_take_the_gpus_in_turn(monkeypatch):
    import multiprocessing
    import os

    from offcal.parts import _init_worker

    counter = multiprocessing.get_context("spawn").Value("i", 0)
    seen = []
    for _ in range(5):
        _init_worker({"OFFCAL_N_GPU": "2"}, counter)
        seen.append(os.environ["OFFCAL_CUDA_DEVICE"])
    monkeypatch.delenv("OFFCAL_CUDA_DEVICE")
    monkeypatch.delenv("OFFCAL_N_GPU")
    assert seen == ["0", "1", "0", "1", "0"]


def test_time_backends_reports_a_rate_per_backend(tmp_path):
    from offcal.parts import time_backends, uses_batched_values

    part = Part("tiny", "F3", (5,), (0, 1), "is_methods")
    rates = time_backends(part, ("numpy",), workers=2, per_n=1, scratch=tmp_path)
    assert set(rates) == {"numpy"} and rates["numpy"] > 0
    assert not list(tmp_path.glob("numpy/*"))
    assert uses_batched_values("study_l1") and uses_batched_values("posterior_a10")
    assert not uses_batched_values("ensemble_calibrated")


def test_a_file_holding_one_method_of_one_dataset_is_not_complete(tmp_path):
    """An interrupted file with only the first method's row of the first dataset must not count
    that dataset as done, however few datasets the file holds."""
    part = Part("tiny", "F3", (5,), (0, 1), "is_methods")
    ref = tmp_path / "ref"
    assert run_part(part, ref, log=lambda s: None)
    lines = (ref / "tiny.csv").read_text().splitlines(keepends=True)
    cut = tmp_path / "cut"
    cut.mkdir()
    (cut / "tiny.csv").write_text(lines[0] + lines[1])  # header and one row
    assert done_jobs(cut / "tiny.csv", expected_methods(part)) == set()
    assert (cut / "tiny.csv").read_text() == lines[0]
    assert run_part(part, cut, log=lambda s: None)
    assert file_digest(cut / "tiny.csv") == file_digest(ref / "tiny.csv")


def test_duplicate_rows_and_a_wrong_marker_are_errors(tmp_path):
    part = Part("tiny", "F3", (5,), (0,), "is_methods")
    assert run_part(part, tmp_path, log=lambda s: None)
    assert check_done(part, tmp_path)
    path = tmp_path / "tiny.csv"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines) + lines[1])  # the first row again
    with pytest.raises(ValueError, match="duplicate"):
        done_jobs(path, expected_methods(part))
    with pytest.raises(ValueError, match="digest"):
        check_done(part, tmp_path)
    with pytest.raises(ValueError, match="digest"):
        run_part(part, tmp_path, log=lambda s: None)


def test_every_finished_part_on_disk_is_complete_for_its_methods():
    """The finished parts in results/raw (when present) have every method for every dataset."""
    raw = Path("results/raw")
    for name, part in PARTS.items():
        marker = raw / f"{name}.done"
        if marker.exists():
            if marker.read_text().startswith("canonical:"):  # written by run_part
                assert check_done(part, raw)
            csv_path = raw / f"{name}.csv"
            before = csv_path.read_bytes()
            assert len(done_jobs(csv_path, expected_methods(part))) == len(part.jobs()), name
            assert csv_path.read_bytes() == before  # nothing was trimmed
