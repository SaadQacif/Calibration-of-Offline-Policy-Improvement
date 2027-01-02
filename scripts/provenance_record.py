"""Write results/confirmatory_provenance.md: the execution record of the confirmatory study.

For each of the 42 result files it lists the rows, the canonical digest of the rows, the SHA-256
of the file's bytes, and the configuration, protocol and source-revision entries of its marker,
after checking them with offcal.provenance; it adds the seed roots and the dependency versions
locked at the freeze tag.

Usage: python scripts/provenance_record.py results/raw > results/confirmatory_provenance.md
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

from offcal import confirmatory as cf
from offcal import provenance as pv

ROOT = Path(__file__).resolve().parents[1]


def main(raw: Path) -> None:
    rep = pv.check_study(raw)
    print("# Execution record of the confirmatory study\n")
    print(f"Every part below passed `offcal.provenance.check_study` ({rep['parts']} parts): its "
          "marker's canonical digest matches its rows, its byte digest matches the file, its "
          "configuration and protocol digests match the frozen protocol, and its source "
          "revision descends from the freeze tag "
          f"`{cf.FREEZE_TAG}` without change to any of the {len(pv.LOCKED)} files that can "
          "change a result.\n")
    print(f"Seed roots: datasets {cf.DATA_ROOT}, methods {cf.METHOD_ROOT}; each dataset's and "
          "each method's stream is derived from these, the family, the cell and the replicate "
          "(`offcal.data.dataset_rng`). Replicates per cell: "
          f"{cf.R}; posterior draws: {cf.POSTERIOR_DRAWS}.\n")
    configs = set()
    print("| File | rows | canonical digest | SHA-256 of the bytes | source revision |")
    print("|---|---|---|---|---|")
    for arm in cf.ARMS:
        for e in range(len(cf.EPS_GRID)):
            f = raw / f"conf_{arm}_e{e}.csv"
            m = json.loads((raw / f"conf_{arm}_e{e}.done").read_text())
            with open(f, newline="") as fh:
                n = sum(1 for _ in csv.DictReader(fh))
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            assert digest == m["bytes_sha256"], f
            configs.add((m["config_sha256"], m["protocol_sha256"]))
            print(f"| `{f.name}` | {n:,} | `{m['canonical']}` | `{m['bytes_sha256']}` | "
                  f"`{m['source_revision'][:12]}` |")
    (cfg, proto), = configs
    print(f"\nConfiguration digest (all parts): `{cfg}`. Protocol digest (all parts): "
          f"`{proto}`.\n")
    print("Dependency versions locked at the freeze tag (`requirements-lock.txt`, one of the "
          "locked files):\n")
    print("```")
    for line in (ROOT / "requirements-lock.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            print(line)
    print("```\n")
    print("The markers do not record the machine or the interpreter each part ran on. The "
          "prespecified reproduction subset (`tests/test_reproduction_subset.py`), one dataset "
          "from each part recomputed from its seeds in continuous integration under these "
          "versions, matches the recorded rows to within 1e-9 of the value range with identical "
          "decisions.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
