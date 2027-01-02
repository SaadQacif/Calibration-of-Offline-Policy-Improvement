"""Verify a fresh run of the confirmatory study against the original execution.

This is a verification layer separate from the frozen runner; it imports from the study only the
list of field names, levels, arms and behaviour mixes. results/confirmatory_provenance.md is the
immutable record of the original execution: for each of the 42 parts, its row count, the
canonical digest of its rows and the SHA-256 of its bytes. For each part this script

1. authenticates the original file: its byte SHA-256 and canonical digest must equal the record;
2. refuses to compare a directory with itself or with a directory that contains or lies inside
   the other, and refuses a new file that is the original file or a byte-for-byte copy of it
   (a new run writes its own timings);
3. validates both files: the exact header, the recorded row count, no duplicate row, the same set
   of (family, draw, eps, n, replicate, method) rows in both, finite truths, value ranges and
   concentrabilities, and, in every row not marked failed, bounds that are finite or equal to
   -inf exactly where the original's are;
4. compares every scientifically relevant field row by row, whatever the canonical digests say:
   the identifiers exactly; the failure flag and the unseen-support flag exactly; the true
   improvement, the value range and the four bounds to within 1e-9 of the value range; C* and the
   candidate's concentrability to a relative 1e-9; and, exactly, the low-coverage class
   (C* >= 10) and the miss (L > Delta) and certification (L > 0) indicators at all four levels.
   Timings and error messages are not compared.

It exits with status 1 if anything fails. A canonical digest that matches is reported but proves
nothing by itself: digests keep nine significant digits, so two runs can share one and still
differ in a decision.

Usage: python scripts/compare_reproduction.py NEW_RAW_DIR ORIGINAL_RAW_DIR
"""

import csv
import hashlib
import math
import re
import sys
from pathlib import Path

from offcal import confirmatory as cf
from offcal.reproduce import file_digest

ROOT = Path(__file__).resolve().parents[1]
ID = ("family", "draw", "eps", "n", "replicate", "method")
EXACT = ("failed", "cert_misses_support")
BY_RANGE = ("delta_true", "value_range") + tuple(f"lb_{d:g}" for d in cf.DELTAS)
RELATIVE = ("cstar", "c_candidate")
LOW_COVERAGE = 10.0
TOL = 1e-9


class VerificationError(Exception):
    pass


def recorded() -> dict[str, tuple[int, str, str]]:
    """name -> (rows, canonical digest, byte SHA-256) from the execution record."""
    text = (ROOT / "results" / "confirmatory_provenance.md").read_text()
    out = {}
    pattern = (r"\| `(conf_[\w.]+\.csv)` \| ([\d,]+) \| `([0-9a-f]{64})` \| "
               r"`([0-9a-f]{64})` \|")
    for name, rows, canon, raw in re.findall(pattern, text):
        out[name] = (int(rows.replace(",", "")), canon, raw)
    return out


def check_directories(new: Path, old: Path) -> None:
    a, b = new.resolve(), old.resolve()
    if a == b or a in b.parents or b in a.parents:
        raise VerificationError(f"the new directory {new} and the original {old} overlap")


def authenticate(path: Path, rows: int, canon: str, raw: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != raw:
        raise VerificationError(f"{path}: not the original file (byte digest differs)")
    if file_digest(path) != canon:
        raise VerificationError(f"{path}: canonical digest differs from the record")


def _float(r: dict, k: str, where: str) -> float:
    try:
        return float(r[k])
    except (TypeError, ValueError) as exc:
        raise VerificationError(f"{where}: field {k} is not a number: {r[k]!r}") from exc


def load(path: Path, rows: int) -> dict:
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        if tuple(rd.fieldnames or ()) != tuple(cf.FIELDS):
            raise VerificationError(f"{path}: header differs from the protocol's fields")
        out: dict = {}
        n = 0
        for r in rd:
            n += 1
            if None in r or any(v is None for v in r.values()):
                raise VerificationError(f"{path}: row {n} has the wrong number of fields")
            key = tuple(r[k] for k in ID)
            if key in out:
                raise VerificationError(f"{path}: duplicate row {key}")
            where = f"{path.name} {key}"
            for k in ("delta_true", "value_range", "cstar"):
                if not math.isfinite(_float(r, k, where)):
                    raise VerificationError(f"{where}: {k} is not finite")
            if _float(r, "value_range", where) <= 0:
                raise VerificationError(f"{where}: value range is not positive")
            if r["failed"] not in ("True", "False") or r["cert_misses_support"] not in (
                    "True", "False"):
                raise VerificationError(f"{where}: a flag is not True or False")
            if r["failed"] == "False":
                for d in cf.DELTAS:
                    x = _float(r, f"lb_{d:g}", where)
                    if math.isnan(x) or x == math.inf:
                        raise VerificationError(f"{where}: bound at {d:g} is {x}")
            out[key] = r
    if n != rows:
        raise VerificationError(f"{path}: {n} rows, the record says {rows}")
    return out


def compare_rows(a: dict, b: dict, name: str) -> list[str]:
    """Differences between the new rows a and the original rows b of one part."""
    if a.keys() != b.keys():
        return [f"{name}: the rows are not the same datasets and methods"]
    bad = []
    for key, r in a.items():
        s = b[key]
        where = f"{name} {key}"
        for k in EXACT:
            if r[k] != s[k]:
                bad.append(f"{where}: {k} differs")
        vr = float(s["value_range"])
        for k in BY_RANGE:
            if r["failed"] == "True" and k.startswith("lb_"):
                continue
            x, y = float(r[k]), float(s[k])
            if math.isinf(x) or math.isinf(y):
                if x != y:
                    bad.append(f"{where}: {k} differs")
            elif abs(x - y) > TOL * vr:
                bad.append(f"{where}: {k} differs")
        for k in RELATIVE:
            x, y = float(r[k]), float(s[k])
            if math.isinf(x) or math.isinf(y):
                if x != y:
                    bad.append(f"{where}: {k} differs")
            elif abs(x - y) > TOL * max(abs(y), 1.0):
                bad.append(f"{where}: {k} differs")
        if (float(r["cstar"]) >= LOW_COVERAGE) != (float(s["cstar"]) >= LOW_COVERAGE):
            bad.append(f"{where}: low-coverage class differs")
        if r["failed"] == "True" or s["failed"] == "True":
            continue
        dn, do = float(r["delta_true"]), float(s["delta_true"])
        for d in cf.DELTAS:
            x, y = float(r[f"lb_{d:g}"]), float(s[f"lb_{d:g}"])
            if (x > dn) != (y > do):
                bad.append(f"{where}: miss at {d:g} differs")
            if (x > 0) != (y > 0):
                bad.append(f"{where}: certification at {d:g} differs")
    return bad


def verify_part(new: Path, old: Path, rows: int, canon: str, raw: str) -> tuple[bool, list[str]]:
    """Authenticate the original, validate both files and compare them. Returns whether the
    new file has the original canonical digest, and the differences."""
    if new.resolve() == old.resolve():
        raise VerificationError(f"{new} is the original file")
    authenticate(old, rows, canon, raw)
    if hashlib.sha256(new.read_bytes()).hexdigest() == raw:
        raise VerificationError(f"{new}: a byte-for-byte copy of the original, timings included, "
                                "not a new run")
    a, b = load(new, rows), load(old, rows)
    return file_digest(new) == canon, compare_rows(a, b, new.name)


def main(new_raw: Path, old_raw: Path) -> int:
    rec = recorded()
    want = {f"conf_{a}_e{e}.csv" for a in cf.ARMS for e in range(len(cf.EPS_GRID))}
    try:
        if set(rec) != want:
            raise VerificationError("the execution record does not list the 42 parts")
        check_directories(new_raw, old_raw)
        problems: list[str] = []
        same = 0
        for name in sorted(want):
            match, bad = verify_part(new_raw / name, old_raw / name, *rec[name])
            same += match
            problems += bad
    except (VerificationError, FileNotFoundError) as exc:
        print(f"FAILED: {exc}")
        return 1
    print(f"42 original parts authenticated; {same} of 42 new parts have the original canonical "
          f"digest; {len(problems)} differences in the row-by-row comparison.")
    for p in problems[:50]:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
