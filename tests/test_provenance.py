"""Provenance checks of the confirmatory results (offcal.provenance)."""

import csv
import json
import subprocess
import sys

import pytest

from offcal import confirmatory as cf
from offcal import provenance as pv

pytestmark = pytest.mark.skipif(not cf.heldout_allowed(),
                                reason="needs the freeze tag and the history since it")


def test_locked_files_cover_the_runner_import_closure():
    code = ("import sys; from offcal import confirmatory as cf; cf.methods(); "
            "import offcal.reproduce; "
            "print(' '.join(sorted(m for m in sys.modules if m.startswith('offcal'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    loaded = {m.split(".", 1)[1] if "." in m else "__init__" for m in out.stdout.split()}
    assert loaded <= set(pv.MODULES)


def test_working_tree_matches_the_tag():
    assert pv.locked_changes() == []


@pytest.fixture
def part(tmp_path):
    rows = cf.run_dataset("G2", 5, 0, 0)
    path = tmp_path / "conf_G2_e5.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cf.FIELDS)
        w.writeheader()
        w.writerows(rows)
    m = dict(cf.marker(path), source_revision=pv.freeze_commit())
    path.with_suffix(".done").write_text(json.dumps(m))
    return path


def _set(path, **kw):
    m = json.loads(path.with_suffix(".done").read_text())
    m.update(kw)
    m = {k: v for k, v in m.items() if v is not None}
    path.with_suffix(".done").write_text(json.dumps(m))


def test_valid_part_passes(part):
    assert pv.check_part(part) == pv.freeze_commit()


def test_the_identifier_recorded_at_execution_leads_to_the_freeze_commit(part):
    (recorded, present), = pv.REISSUED.items()
    assert present == pv.freeze_commit() and pv.locked_tree() == pv.LOCKED_TREE
    _set(part, source_revision=recorded)
    assert pv.check_part(part) == recorded


@pytest.mark.parametrize("bad", ["unknown", "0" * 40, "7bbd999", None])
def test_tampered_source_revision_is_refused(part, bad):
    _set(part, source_revision=bad)
    with pytest.raises(pv.ProvenanceError):
        pv.check_part(part)


def test_revision_before_the_freeze_is_refused(part):
    parent = subprocess.run(["git", "rev-parse", f"{pv.freeze_commit()}^"], cwd=cf._repo(),
                            capture_output=True, text=True, check=True).stdout.strip()
    _set(part, source_revision=parent)
    with pytest.raises(pv.ProvenanceError, match="descend"):
        pv.check_part(part)


def test_edited_rows_are_refused(part):
    part.write_text(part.read_text().replace("hcope_eb", "hcope_EB", 1))
    with pytest.raises(pv.ProvenanceError, match="does not match"):
        pv.check_part(part)
