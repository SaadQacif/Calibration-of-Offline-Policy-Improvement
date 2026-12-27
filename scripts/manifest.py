"""Write or check results/MANIFEST.sha256 (roadmap step 16).

Raw CSV files get the canonical digest of offcal.reproduce (timings dropped, 9 significant
digits); every other file gets its plain SHA-256. ``--check`` recomputes every listed digest and
fails if any differs or a listed file is missing.

Usage: python scripts/manifest.py [--check] [files ...]
"""

import argparse
import hashlib
import sys
from pathlib import Path

from offcal.reproduce import file_digest

MANIFEST = Path("results/MANIFEST.sha256")


def digest(path: Path) -> str:
    if path.suffix == ".csv":
        return "canonical:" + file_digest(path)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    if args.check:
        bad = 0
        for line in MANIFEST.read_text().splitlines():
            want, name = line.split("  ", 1)
            p = Path(name)
            got = digest(p) if p.exists() else "missing"
            ok = got == want
            bad += not ok
            print(f"{'OK  ' if ok else 'DIFF'} {name}")
        sys.exit(1 if bad else 0)
    lines = [f"{digest(Path(f))}  {f}" for f in sorted(args.files)]
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files -> {MANIFEST}")


if __name__ == "__main__":
    main()
