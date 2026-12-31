"""offcal.confirmatory: the frozen-protocol gate, the stand-in pipeline, validation and storage.

No held-out arm is touched: every run here uses stand-ins."""

import json
import socket
import subprocess

import numpy as np
import pytest

from offcal import confirmatory as cf
from offcal.heldout import g4, g4_reference_policy


def test_arm_concentrations():
    assert [cf._alpha(a) for a in cf.ARMS] == [1.0, 1.0, 1.0, 0.1, 10.0, 1.0, 1.0]
    assert [cf._alpha(a) for a in cf.STANDINS] == [1.0, 1.0, 1.0, 0.1, 10.0, 1.0, 1.0]


def test_held_out_arms_are_refused_before_the_freeze(monkeypatch):
    monkeypatch.setattr(cf, "heldout_allowed", lambda: False)
    cf._environment.cache_clear()
    for arm in cf.ARMS:
        with pytest.raises(PermissionError):
            cf.environment(arm, 0, 0, 0)


def test_no_freeze_tag_means_no_held_out_data():
    if cf._git("rev-parse", "--verify", "--quiet", f"refs/tags/{cf.FREEZE_TAG}").returncode == 0:
        pytest.skip("the protocol is frozen in this checkout")
    assert not cf.heldout_allowed()


def test_stand_in_rows_hold_every_method_and_validate():
    rows = cf.run_dataset("SG3", 2, 1, 7)
    assert [r["method"] for r in rows] == list(cf.expected_methods("SG3", rows[0]["cstar"]))
    cf.validate_rows("SG3", 2, rows)
    assert not any(r["failed"] for r in rows)
    again = cf.run_dataset("SG3", 2, 1, 7)
    for a, b in zip(rows, again, strict=True):
        assert {k: v for k, v in a.items() if k != "seconds"} == \
               {k: v for k, v in b.items() if k != "seconds"}


def test_g4_draws_one_mdp_per_dataset_and_its_policy_ignores_the_kernel():
    seen = {cf.g4_draw(i, j, r) for i in range(6) for j in range(4) for r in range(1000)}
    assert seen == set(range(24000))
    env = cf.environment("SG4c10", 3, 2, 11)
    d = cf.g4_draw(3, 2, 11)
    np.testing.assert_array_equal(env.pi_ref, g4_reference_policy(d, stream=cf.STANDIN_STREAM))
    np.testing.assert_array_equal(env.mdp.P, g4(d, 10.0, stream=cf.STANDIN_STREAM).P)
    # the three stand-in arms share the policy and differ in the kernel
    a, b = cf.environment("SG4", 3, 2, 11), cf.environment("SG4c0.1", 3, 2, 11)
    np.testing.assert_array_equal(a.pi_ref, b.pi_ref)
    assert not np.allclose(a.mdp.P, b.mdp.P)
    # stand-ins never use the held-out stream
    assert not np.allclose(cf.environment("SG4", 0, 0, 0).mdp.P, g4(0).P)


def test_g3_uses_the_50_draws_of_the_coverage_table_20_datasets_each():
    """scripts/heldout_coverage.py counts G3's low-coverage datasets as 20 per draw and cell."""
    draws = [cf.environment("SG3", 0, 0, r).draw for r in range(cf.R)]
    assert draws == [r // 20 for r in range(cf.R)]
    assert cf.environment("SG2", 3, 1, 999).draw == 0


def test_method_12_runs_exactly_on_low_coverage_datasets_of_g2_to_g4():
    assert cf.expected_methods("G4", 10.0) == cf.ALL_METHODS
    assert cf.expected_methods("G4", 9.999) == cf.METHODS
    for arm in ("G4c0.1", "G4c10", "G5", "G6", "SG5", "SG6"):
        assert cf.expected_methods(arm, 1e6) == cf.METHODS
    env = cf.environment("SG4", 0, 0, 3)
    rows = cf.run_dataset("SG4", 0, 0, 3)
    want = cf.ALL_METHODS if rows[0]["cstar"] >= 10 else cf.METHODS
    assert [r["method"] for r in rows] == list(want)
    cf.validate_rows("SG4", 0, rows)
    assert env.draw == cf.g4_draw(0, 0, 3)
    # the method's random stream is its place in the full list, whatever else runs
    if rows[0]["cstar"] < 10:
        rows = cf.run_dataset("SG4", 0, 0, 3, method_list=cf.methods()[:5])
    with pytest.raises(ValueError):
        cf.validate_rows("SG4", 0, [r for r in rows if r["method"] != "hcope_eb"])


def test_g5_and_g6_stand_ins_run_and_g6_uses_20_datasets_per_draw():
    assert cf.environment("SG5", 1, 0, 999).draw == 0
    assert [cf.environment("SG6", 0, 0, r).draw for r in (0, 19, 20, 999)] == [0, 0, 1, 49]
    for arm in ("SG5", "SG6"):
        rows = cf.run_dataset(arm, 4, 0, 1)
        assert [r["method"] for r in rows] == list(cf.METHODS)
        cf.validate_rows(arm, 4, rows)
        assert not any(r["failed"] for r in rows)


def test_validation_rejects_wrong_rows():
    rows = cf.run_dataset("SG2", 1, 0, 3)
    with pytest.raises(ValueError):
        cf.validate_rows("SG2", 1, rows[:-1])  # a method missing
    with pytest.raises(ValueError):
        cf.validate_rows("SG2", 1, rows + rows[:1])  # a method twice
    with pytest.raises(ValueError):
        cf.validate_rows("SG2", 2, rows)  # wrong eps for the part
    bad = [dict(r) for r in rows]
    bad[0]["delta_true"] = float("nan")
    with pytest.raises(ValueError):
        cf.validate_rows("SG2", 1, bad)
    assert not cf.eligible("SG2", "spibb")
    with pytest.raises(ValueError):
        cf.run_dataset("SG2", 1, 0, 3, method_list=[type("M", (), {"name": "spibb"})()])


def test_parts_resume_reject_corruption_and_bind_their_marker(tmp_path):
    jobs = [(0, r) for r in range(3)]
    assert not cf.run_part("SG2", 0, tmp_path, jobs=jobs, log=lambda s: None)
    path = tmp_path / "conf_SG2_e0.csv"
    assert len(cf.written(path)) == 3
    text = path.read_text()
    digest = cf._canonical(path)
    lines = text.splitlines(keepends=True)
    # a torn last line and an incomplete last dataset are removed
    path.write_text("".join(lines[:-2]) + lines[-2][:15])
    assert len(cf.written(path)) == 2
    assert not cf.run_part("SG2", 0, tmp_path, jobs=jobs, log=lambda s: None)
    assert cf._canonical(path) == digest  # the same rows, timings aside
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    # a duplicated dataset inside the file is an error, not something to drop
    path.write_text(lines[0] + "".join(lines[1:6]) + "".join(lines[1:6]) + "".join(lines[6:]))
    with pytest.raises(ValueError):
        cf.written(path)
    path.write_text(text)
    # a second writer is refused; a lock left by a process that has ended is taken over
    with cf._Lock(path), pytest.raises(RuntimeError):
        cf.run_part("SG2", 0, tmp_path, jobs=jobs, log=lambda s: None)
    dead = subprocess.Popen(["true"])
    dead.wait()
    path.with_suffix(".lock").write_text(f"{socket.gethostname()} {dead.pid}\n")
    assert not cf.run_part("SG2", 0, tmp_path, jobs=jobs, log=lambda s: None)
    assert not path.with_suffix(".lock").exists()
    # a marker binds digest, bytes, configuration and protocol
    m = cf.marker(path)
    path.with_suffix(".done").write_text(json.dumps(m))
    assert cf.check_marker(path)
    path.with_suffix(".done").write_text(json.dumps(dict(m, config_sha256="0" * 64)))
    with pytest.raises(ValueError):
        cf.check_marker(path)
    path.with_suffix(".done").write_text(json.dumps(m))
    path.write_text(text + lines[1])  # bytes change
    with pytest.raises(ValueError):
        cf.check_marker(path)


def test_runner_matches_the_development_runner(monkeypatch):
    """On a development family, with the development seeds and method order, the confirmatory
    runner gives the development runner's rows: same data, candidate, truth and bounds."""
    from offcal import runner
    from offcal.certifiers import track_a_methods

    family, i, j, rep = "F3", 2, 0, 123
    mdp, draw = runner.family_mdp(family, rep, 1000)
    facts = runner._facts(mdp)
    env = cf.Environment(mdp, draw, facts.pi_ref, facts.pi_star, facts.value_lo, facts.value_hi)
    monkeypatch.setattr(cf, "environment", lambda *a: env)
    monkeypatch.setattr(cf, "eligible", lambda *a: True)
    monkeypatch.setattr(cf, "DATA_ROOT", runner.DATA_ROOT)
    monkeypatch.setattr(cf, "METHOD_ROOT", runner.METHOD_ROOT)
    monkeypatch.setitem(cf.FAMILY_IDS, "SG3", runner.FAMILY_IDS[family])
    ours = cf.run_dataset("SG3", i, j, rep, method_list=track_a_methods())
    theirs = runner.run_dataset(family, i, cf.EPS_GRID[i], j, cf.N_GRID[j], rep, 1000,
                                track_a_methods())
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        for k in ("draw", "cstar", "c_candidate", "delta_true", "value_range",
                  "cert_misses_support", "method", "failed", "lb_0.01", "lb_0.05", "lb_0.1",
                  "lb_0.2"):
            assert a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]), k


def test_configuration_hash_is_stable():
    assert cf.config_sha256() == cf.config_sha256()
    assert len(cf.config_sha256()) == 64
    assert cf.CONFIG["posterior_draws"] == 1999
