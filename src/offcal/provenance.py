"""Provenance of the confirmatory results.

The runner (:mod:`offcal.confirmatory`) is frozen, and its own marker check compares a part's rows,
configuration and protocol with the marker it wrote. This module adds the checks that a reader of
the results needs and that the frozen runner does not make:

1. every part's marker names the source revision it was computed at, as a full commit hash that
   exists in the repository, descends from the freeze tag and differs from the tag's commit in no
   file that can change a result (:data:`LOCKED`), so a part computed at a later commit that only
   changed documentation is accepted and one computed at any other commit is refused;
2. the working tree differs from the tag in none of those files, so the code that would rerun the
   study is the code that ran it.

:data:`LOCKED` is the preregistration, the dependency lock, the two confirmatory scripts and every
module that the runner imports when it runs its methods (``tests/test_provenance.py`` checks that
the list covers that import closure). A check that fails raises :class:`ProvenanceError`.

On 2 January 2027 the LaTeX sources of the paper were removed from the history, which gave the
freeze commit a new identifier. The markers keep the identifier recorded at execution, and
:data:`REISSUED` leads from it to the present one. The locked files are the same at both, which
:data:`LOCKED_TREE` pins by content (docs/confirmatory_study.md, Execution).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from . import confirmatory as cf

MODULES = ("__init__", "backend", "benchmark", "certifiers", "confirmatory", "constructive",
           "coverage", "data", "exact", "families", "heldout", "mdp", "ope", "posterior",
           "reproduce", "sparse", "sparsemodels")
LOCKED = ("PREREGISTRATION.md", "requirements-lock.txt", "scripts/run_confirmatory.py",
          "scripts/confirmatory_report.py", *(f"src/offcal/{m}.py" for m in MODULES))
#: identifier recorded in the markers -> present identifier of the same commit
REISSUED = {"7bbd99989c71175edf5c72e346de85e63160520b":
            "bb1a67a6b00319375ec0c4e871451b1054ec235e"}
#: SHA-256 of the listing ``git ls-tree <freeze commit> -- <LOCKED>``, which names every locked
#: file with the digest of its content
LOCKED_TREE = "6a91e3118b185cd0489fff5ca23b73b967da6bafd3b51eb6a3a4b7c6b4de0711"
_HASH = re.compile(r"[0-9a-f]{40}")


class ProvenanceError(RuntimeError):
    pass


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cf._repo(), capture_output=True, text=True,
                          check=False)


def freeze_commit() -> str:
    """The commit that the freeze tag points at."""
    out = _git("rev-parse", "--verify", "--quiet", f"refs/tags/{cf.FREEZE_TAG}^{{commit}}")
    if out.returncode != 0:
        raise ProvenanceError(f"the {cf.FREEZE_TAG} tag is missing from this clone")
    return out.stdout.strip()


def locked_changes(rev: str | None = None) -> list[str]:
    """Locked files that differ between the freeze commit and ``rev`` (the working tree when
    ``rev`` is None), untracked and uncommitted changes included."""
    args = ["diff", "--name-only", freeze_commit()] + ([rev] if rev else []) + ["--", *LOCKED]
    out = _git(*args)
    if out.returncode != 0:
        raise ProvenanceError(f"git diff failed: {out.stderr.strip()}")
    return sorted(out.stdout.split())


def locked_tree() -> str:
    """Digest of the locked files at the freeze commit, to compare with :data:`LOCKED_TREE`."""
    out = _git("ls-tree", freeze_commit(), "--", *LOCKED)
    if out.returncode != 0:
        raise ProvenanceError(f"git ls-tree failed: {out.stderr.strip()}")
    return hashlib.sha256(out.stdout.encode()).hexdigest()


def check_revision(rev: object) -> str:
    """The execution revision recorded in a marker, checked as described in the module."""
    if not isinstance(rev, str) or not _HASH.fullmatch(rev):
        raise ProvenanceError(f"source revision {rev!r} is not a full commit hash")
    present = REISSUED.get(rev, rev)
    if _git("cat-file", "-e", f"{present}^{{commit}}").returncode != 0:
        raise ProvenanceError(f"source revision {rev} is not a commit of this repository")
    if _git("merge-base", "--is-ancestor", freeze_commit(), present).returncode != 0:
        raise ProvenanceError(f"source revision {rev} does not descend from {cf.FREEZE_TAG}")
    changed = locked_changes(present)
    if changed:
        raise ProvenanceError(f"source revision {rev} differs from {cf.FREEZE_TAG} in {changed}")
    return rev


def check_part(path: Path) -> str:
    """One part: its marker matches its rows, configuration and protocol, and names a valid
    execution revision. Returns that revision."""
    path = Path(path)
    try:
        if not cf.check_marker(path):
            raise ProvenanceError(f"{path}: no marker")
    except ValueError as exc:
        raise ProvenanceError(str(exc)) from exc
    want = json.loads(path.with_suffix(".done").read_text())
    if "source_revision" not in want:
        raise ProvenanceError(f"{path}: the marker records no source revision")
    return check_revision(want["source_revision"])


def check_study(raw: Path) -> dict:
    """Every part of the confirmatory study under ``raw``, and the working tree."""
    if locked_tree() != LOCKED_TREE:
        raise ProvenanceError(f"the locked files at {cf.FREEZE_TAG} are not the recorded ones")
    changed = locked_changes()
    if changed:
        raise ProvenanceError(f"the working tree differs from {cf.FREEZE_TAG} in {changed}")
    revisions: dict[str, str] = {}
    for arm in cf.ARMS:
        for e in range(len(cf.EPS_GRID)):
            p = Path(raw) / f"conf_{arm}_e{e}.csv"
            revisions[p.name] = check_part(p)
    return {"freeze_commit": freeze_commit(), "parts": len(revisions),
            "source_revisions": sorted(set(revisions.values()))}
