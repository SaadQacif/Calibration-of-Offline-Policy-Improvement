"""Digests that say whether two runs produced the same results (roadmap step 16).

A raw result file holds timings, which differ on every run, and floating-point numbers whose last
bits can differ between machines and BLAS builds. The digest of a file is therefore taken over a
canonical form: the timing column is dropped, every number is written with 9 significant digits,
and rows are sorted by their identifying columns. Two runs with the same digest agree on every
recorded quantity to 9 significant digits, which is far finer than any quantity the study reports.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable
from pathlib import Path

DROP = ("seconds",)
KEY = ("family", "draw", "eps", "n", "replicate", "method")
DIGITS = 9


def _canonical_value(v: object) -> str:
    s = str(v)
    try:
        x = float(s)
    except ValueError:
        return s
    if x != x:  # NaN
        return "nan"
    if x in (float("inf"), float("-inf")):
        return s.strip().lower().lstrip("+") if s.strip() else str(x)
    return f"{x:.{DIGITS}g}" if x != 0 else "0"


def row_digest(rows: Iterable[dict]) -> str:
    """SHA-256 of the canonical form of a list of result rows."""
    rows = list(rows)
    if not rows:
        return hashlib.sha256(b"").hexdigest()
    cols = sorted(k for k in rows[0] if k not in DROP)
    keys = [k for k in KEY if k in cols]

    def sort_key(r: dict) -> tuple:
        return tuple(_canonical_value(r[k]) for k in keys)

    h = hashlib.sha256((",".join(cols) + "\n").encode())
    for r in sorted(rows, key=sort_key):
        h.update((",".join(_canonical_value(r.get(c, "")) for c in cols) + "\n").encode())
    return h.hexdigest()


def file_digest(path: str | Path) -> str:
    with open(path, newline="") as fh:
        return row_digest(csv.DictReader(fh))
