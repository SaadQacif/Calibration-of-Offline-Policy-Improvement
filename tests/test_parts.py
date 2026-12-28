"""offcal.parts: the same rows as the scripts that define each part, and resumption."""

import sys
from pathlib import Path

import numpy as np

from offcal.parts import PARTS, REMAINING, Part, done_jobs, run_job, run_part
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
    assert len(done_jobs(path)) <= 2
    assert run_part(part, path.parent, log=lambda s: None)
    assert file_digest(path) == file_digest(ref / "tiny.csv")
    assert (path.parent / "tiny.done").read_text().strip() == f"canonical:{file_digest(path)}"


def test_deadline_stops_with_finished_datasets_saved(tmp_path):
    part = Part("tiny", "F3", (5,), (0, 1, 2), "is_methods")
    assert not run_part(part, tmp_path, deadline=0.0, log=lambda s: None)
    assert len(done_jobs(tmp_path / "tiny.csv")) == 1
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
