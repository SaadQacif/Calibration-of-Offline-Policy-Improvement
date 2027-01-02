"""Check the provenance of the confirmatory results (offcal.provenance); exits 1 on any failure.

Without a directory it checks only that the freeze tag exists and that no file that can change a
result differs from it. With the directory of raw results it also checks every part's marker and
execution revision.

Usage: python scripts/verify_provenance.py [results/raw]
"""

import sys

from offcal import confirmatory as cf
from offcal import provenance as pv


def main() -> int:
    try:
        commit = pv.freeze_commit()
        if pv.locked_tree() != pv.LOCKED_TREE:
            raise pv.ProvenanceError("the locked files at the tag are not the recorded ones")
        changed = pv.locked_changes()
        if changed:
            raise pv.ProvenanceError(f"the working tree differs from the tag in {changed}")
        if not cf.heldout_allowed():
            raise pv.ProvenanceError("the runner's own freeze check fails")
        print(f"{cf.FREEZE_TAG} -> {commit}; {len(pv.LOCKED)} locked files unchanged")
        if len(sys.argv) > 1:
            rep = pv.check_study(sys.argv[1])
            print(f"{rep['parts']} parts: markers match; executed at {rep['source_revisions']}")
    except pv.ProvenanceError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
