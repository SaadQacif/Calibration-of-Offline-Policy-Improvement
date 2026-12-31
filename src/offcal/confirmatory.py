"""The confirmatory study (PREREGISTRATION.md v1.0; docs/SCOPE_REFINEMENT.md).

Seven arms are run: river swim (G2), sparse random MDPs (G3), Dirichlet MDPs drawn from the
posterior's prior (G4), two arms of G4 whose true transitions are drawn with concentration 0.1
and 10 (G4c0.1, G4c10), a two-room gridworld (G5) and larger sparse MDPs (G6). Each arm has the
grid of six values of eps and four values of n with R = 1,000 datasets per cell. The five
retained methods run on every dataset, and the simulation-calibrated ensemble (method 12) on the
low-coverage datasets of G2, G3 and G4.

The held-out arms are served only when the preregistration is frozen: a git tag named
``FREEZE_TAG`` must exist, and the protocol, this module and the report script must be unchanged
since it (`heldout_allowed`). Until then the same pipeline runs on stand-ins (SG2 to SG6), random
MDPs of the same sizes and laws drawn from a seed stream that no family uses, so that every step
can be checked without touching a held-out family.

Results are written part by part (one arm and one eps per part), each dataset's rows in one
write, under a lock that keeps two writers from sharing a file. A finished part gets a marker
holding the canonical digest of its rows, the SHA-256 of its bytes, the configuration hash, the
protocol hash and the source revision; a part is accepted only if all of them match.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .benchmark import candidate_policy, make_problem
from .coverage import behaviour_policy, optimal_policy, reference_policy
from .data import dataset_rng, sample_trajectories, transition_counts
from .exact import concentrability, occupancy, policy_value, value_range
from .families import random_sparse
from .heldout import G3_STREAM, g2, g4, g4_reference_policy, g5, g6
from .mdp import FiniteMDP

FREEZE_TAG = "preregistration-v1.0"
EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)
R = 1000
DRAWS = 50  # MDP draws per cell for G3 and G6, 20 datasets per draw
DELTAS = (0.01, 0.05, 0.10, 0.20)
TIME_LIMIT = 60.0  # seconds per method and dataset
DATA_ROOT, METHOD_ROOT = 20261230, 20261231  # seed roots of the confirmatory study
STANDIN_STREAM = 98  # used by no family
ARMS = ("G2", "G3", "G4", "G4c0.1", "G4c10", "G5", "G6")
STANDINS = tuple("S" + a for a in ARMS)
FAMILY_IDS = {a: 12 + i for i, a in enumerate(ARMS)} | {s: 92 + i for i, s in enumerate(STANDINS)}
METHODS = ("hcope_eb", "posterior", "ensemble_shared", "ensemble_independent", "robust_model")
CALIBRATED = "ensemble_calibrated"  # method 12, on low-coverage datasets of CALIBRATED_ARMS only
ALL_METHODS = (*METHODS, CALIBRATED)
CALIBRATED_ARMS = ("G2", "G3", "G4")
LOW_COVERAGE = 10.0  # C* at or above which a dataset has low coverage
POSTERIOR_DRAWS = 1999
CALIBRATION_SIMULATIONS = 100

CONFIG = {
    "freeze_tag": FREEZE_TAG, "eps_grid": EPS_GRID, "n_grid": N_GRID, "replicates": R,
    "g3_draws": DRAWS, "deltas": DELTAS, "time_limit": TIME_LIMIT, "data_root": DATA_ROOT,
    "method_root": METHOD_ROOT, "arms": ARMS, "family_ids": FAMILY_IDS, "methods": METHODS,
    "posterior_draws": POSTERIOR_DRAWS, "g4_draw": "1000 * (4 * eps_index + n_index) + replicate",
    "calibrated_method": CALIBRATED, "calibrated_arms": CALIBRATED_ARMS,
    "low_coverage": LOW_COVERAGE, "calibration_simulations": CALIBRATION_SIMULATIONS,
}


def config_sha256() -> str:
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def methods() -> list:
    """The retained methods, in the order that fixes their random streams."""
    from .certifiers import DirichletPosterior, EnsembleLCB, HCOPEBernstein, RobustModelBound
    from .constructive import SimulationCalibratedEnsemble

    ms: list = [HCOPEBernstein(), DirichletPosterior(n_samples=POSTERIOR_DRAWS),
                EnsembleLCB(shared_target=True), EnsembleLCB(shared_target=False),
                RobustModelBound(), SimulationCalibratedEnsemble(n_sim=CALIBRATION_SIMULATIONS)]
    assert tuple(m.name for m in ms) == ALL_METHODS
    return ms


def _base(arm: str) -> str:
    return arm[1:] if arm in STANDINS else arm


def expected_methods(arm: str, cstar: float) -> tuple[str, ...]:
    """The methods that run on a dataset: the five retained methods on every arm, and method 12
    as well on the low-coverage datasets of G2, G3 and G4 (and their stand-ins). Coverage is
    exact and method-free, so this choice never depends on any method's output."""
    if arm not in ARMS and arm not in STANDINS:
        raise ValueError(f"unknown arm {arm!r}")
    if _base(arm) in CALIBRATED_ARMS and cstar >= LOW_COVERAGE:
        return ALL_METHODS
    return METHODS


def eligible(arm: str, method: str, cstar: float = 0.0) -> bool:
    """Whether ``method`` runs on a dataset of ``arm`` with coverage ``cstar``."""
    return method in expected_methods(arm, cstar)


# --- the arms -----------------------------------------------------------------------------------

def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=_repo(), capture_output=True, text=True,
                          check=False)


@cache  # once per process: G4 builds an MDP per dataset, and each check runs git twice
def heldout_allowed() -> bool:
    """True only when the freeze tag exists and PREREGISTRATION.md, this module and the report
    script are unchanged since it, so that held-out data are drawn only under the frozen
    protocol."""
    if _git("rev-parse", "--verify", "--quiet", f"refs/tags/{FREEZE_TAG}").returncode != 0:
        return False
    changed = _git("diff", "--quiet", FREEZE_TAG, "--", "PREREGISTRATION.md",
                   "src/offcal/confirmatory.py", "scripts/confirmatory_report.py")
    return changed.returncode == 0


def g4_draw(eps_index: int, n_index: int, replicate: int) -> int:
    """G4 draws a fresh MDP for every dataset: replicate r of the cell (i, j) uses this draw."""
    return 1000 * (len(N_GRID) * eps_index + n_index) + replicate


def _alpha(arm: str) -> float:
    base = arm[1:] if arm.startswith("S") else arm
    return float(base[3:]) if base.startswith("G4c") else 1.0


@dataclass(frozen=True)
class Environment:
    mdp: FiniteMDP
    draw: int
    pi_ref: np.ndarray
    pi_star: np.ndarray
    value_lo: float
    value_hi: float


@cache
def _environment(arm: str, draw: int) -> Environment:
    standin = arm in STANDINS
    base = _base(arm)
    if not standin and not heldout_allowed():
        raise PermissionError(f"held-out arm {arm!r} is served only after the {FREEZE_TAG} tag, "
                              "with the protocol unchanged since it")
    stream = STANDIN_STREAM
    if base == "G2":
        mdp = random_sparse(draw, 6, 2, 2, stream=stream, name="SG2") if standin else g2()
        pi_ref = reference_policy(mdp)[0]
    elif base == "G3":
        mdp = random_sparse(draw, 30, 3, 3, "beta25", stream if standin else G3_STREAM,
                            name=f"{arm}[{draw}]")
        pi_ref = reference_policy(mdp)[0]
    elif base.startswith("G4"):
        s = stream if standin else None
        mdp = g4(draw, _alpha(arm)) if s is None else g4(draw, _alpha(arm), stream=s)
        pi_ref = g4_reference_policy(draw) if s is None else g4_reference_policy(draw, stream=s)
    elif base == "G5":
        mdp = random_sparse(draw, 64, 4, 4, stream=stream, name="SG5") if standin else g5()
        pi_ref = reference_policy(mdp)[0]
    elif base == "G6":
        mdp = (random_sparse(draw, 50, 5, 2, "uniform11", stream, name=f"SG6[{draw}]")
               if standin else g6(draw))
        pi_ref = reference_policy(mdp)[0]
    else:
        raise ValueError(f"unknown arm {arm!r}")
    lo, hi = value_range(mdp)
    return Environment(mdp, draw, pi_ref, optimal_policy(mdp), lo, hi)


def environment(arm: str, eps_index: int, n_index: int, replicate: int) -> Environment:
    base = _base(arm)
    if base in ("G2", "G5"):
        draw = 0
    elif base in ("G3", "G6"):
        draw = replicate // (R // DRAWS)
    else:
        draw = g4_draw(eps_index, n_index, replicate)
    return _environment(arm, draw)


# --- one dataset --------------------------------------------------------------------------------

def run_dataset(arm: str, eps_index: int, n_index: int, replicate: int,
                method_list: list | None = None) -> list[dict]:
    """Every method that runs on this dataset (`expected_methods`), one row each, with the
    exact truth. ``method_list`` replaces the methods, for tests; each must be eligible."""
    env = environment(arm, eps_index, n_index, replicate)
    mdp, eps, n = env.mdp, EPS_GRID[eps_index], N_GRID[n_index]
    pi_b = behaviour_policy(env.pi_ref, mdp, eps)
    fid = FAMILY_IDS[arm]
    data = sample_trajectories(mdp, pi_b, n, dataset_rng(DATA_ROOT, fid, eps_index, n_index,
                                                         replicate))
    cand, cert = data.split(0.5)
    problem = make_problem(mdp, pi_b)
    pi_c = candidate_policy(problem, cand)
    d_b, d_c = occupancy(mdp, pi_b), occupancy(mdp, pi_c)
    tried = transition_counts(cert, mdp.n_states, mdp.n_actions).sum(axis=2) > 0
    cstar = float(concentrability(occupancy(mdp, env.pi_star), d_b))
    base = {"family": arm, "draw": env.draw, "eps": eps, "n": n, "replicate": replicate,
            "cstar": cstar,
            "c_candidate": concentrability(d_c, d_b),
            "delta_true": policy_value(mdp, pi_c) - policy_value(mdp, pi_b),
            "value_range": env.value_hi - env.value_lo,
            "cert_misses_support": bool(np.any((d_c > 0) & ~tried))}
    deltas = np.asarray(DELTAS)
    if method_list is None:
        want = expected_methods(arm, cstar)
        ms = [(k, m) for k, m in enumerate(methods()) if m.name in want]
    else:
        ms = list(enumerate(method_list))
    rows = []
    for k, method in ms:
        if not eligible(arm, method.name, cstar):
            raise ValueError(f"method {method.name!r} is not eligible on {arm!r}")
        rng = dataset_rng(METHOD_ROOT, fid, eps_index, n_index, replicate, k)
        t0 = time.perf_counter()
        error = ""
        try:
            lb = np.asarray(method.lower_bounds(problem, cert, data, pi_c, deltas, rng),
                            dtype=np.float64)
        except Exception as exc:  # noqa: BLE001 (any crash is a failure)
            error, lb = repr(exc), np.full(len(deltas), np.nan)
        seconds = time.perf_counter() - t0
        failed = bool(error) or bool(np.any(np.isnan(lb) | (lb == np.inf))) or seconds > TIME_LIMIT
        row = dict(base, method=method.name, seconds=seconds, failed=failed, error=error)
        row.update({f"lb_{d:g}": float(v) for d, v in zip(DELTAS, lb, strict=True)})
        rows.append(row)
    return rows


FIELDS = ("family", "draw", "eps", "n", "replicate", "cstar", "c_candidate", "delta_true",
          "value_range", "cert_misses_support", "method", "seconds", "failed", "error",
          *(f"lb_{d:g}" for d in DELTAS))


def validate_rows(arm: str, eps_index: int, rows: list[dict]) -> None:
    """Reject rows that cannot come from a correct run of this part."""
    if not rows:
        raise ValueError("no rows")
    if len({r["cstar"] for r in rows}) != 1:
        raise ValueError("rows of one dataset carry different coverage")
    want = expected_methods(arm, rows[0]["cstar"])
    names = [r["method"] for r in rows]
    if sorted(names) != sorted(want) or len(set(names)) != len(names):
        raise ValueError(f"methods {names} are not exactly {want}")
    keys = {(r["family"], r["eps"], r["n"], r["replicate"]) for r in rows}
    if len(keys) != 1:
        raise ValueError("rows of one dataset carry different keys")
    (fam, eps, n, rep), = keys
    if fam != arm or eps != EPS_GRID[eps_index] or n not in N_GRID or not 0 <= rep < R:
        raise ValueError(f"unexpected key {(fam, eps, n, rep)} for part {arm}, eps {eps_index}")
    for r in rows:
        if tuple(r) != FIELDS:
            raise ValueError(f"fields {tuple(r)} differ from {FIELDS}")
        for f in ("cstar", "delta_true", "value_range"):
            if not math.isfinite(r[f]):
                raise ValueError(f"{f} is not finite")
        if not r["failed"] and any(math.isnan(r[f"lb_{d:g}"]) for d in DELTAS):
            raise ValueError("a bound is NaN in a row not marked failed")


# --- parts --------------------------------------------------------------------------------------

def part_name(arm: str, eps_index: int) -> str:
    return f"conf_{arm}_e{eps_index}"


def part_jobs() -> list[tuple[int, int]]:
    return [(j, r) for j in range(len(N_GRID)) for r in range(R)]


def _key(r: dict) -> tuple[str, str]:
    return repr(float(r["n"])), repr(float(r["replicate"]))


def written(path: Path) -> set[tuple[str, str]]:
    """Datasets fully written in the file. A torn last line and an incomplete last dataset are
    removed; a dataset with duplicate or missing methods in the middle of the file is an error,
    since one write holds a whole dataset."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
    lines = data.decode().splitlines(keepends=True)
    if not lines or next(csv.reader([lines[0]])) != list(FIELDS):
        raise ValueError(f"{path}: header differs from the expected fields")
    rows = list(csv.DictReader(io.StringIO("".join(lines))))
    groups: dict[tuple[str, str], list[str]] = {}
    want: dict[tuple[str, str], tuple[str, ...]] = {}
    order: list[tuple[str, str]] = []
    for r in rows:
        k = _key(r)
        if k not in groups:
            order.append(k)
            want[k] = expected_methods(r["family"], float(r["cstar"]))
        groups.setdefault(k, []).append(r["method"])
    complete = set()
    for i, k in enumerate(order):
        ms = groups[k]
        if sorted(ms) == sorted(want[k]) and len(set(ms)) == len(ms):
            complete.add(k)
        elif i != len(order) - 1:
            raise ValueError(f"{path}: dataset {k} is incomplete or duplicated inside the file")
    if len(complete) < len(order) or len(data) < path.stat().st_size:
        body = [ln for ln, r in zip(lines[1:], rows, strict=True) if _key(r) in complete]
        tmp = path.with_suffix(".trim")
        tmp.write_text(lines[0] + "".join(body), newline="")
        os.replace(tmp, path)
    return complete


def _canonical(path: Path) -> str:
    from .reproduce import file_digest

    return file_digest(path)


def marker(path: Path) -> dict:
    head = _git("rev-parse", "HEAD")
    protocol = (_repo() / "PREREGISTRATION.md").read_bytes()
    return {"canonical": _canonical(path),
            "bytes_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "config_sha256": config_sha256(),
            "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
            "source_revision": head.stdout.strip() if head.returncode == 0 else "unknown"}


def check_marker(path: Path) -> bool:
    """True when the part's marker exists and matches its file, the configuration and the
    protocol; a marker that exists and does not match raises an error."""
    m = path.with_suffix(".done")
    if not m.exists():
        return False
    want = json.loads(m.read_text())
    have = marker(path)
    for k in ("canonical", "bytes_sha256", "config_sha256", "protocol_sha256"):
        if want.get(k) != have[k]:
            raise ValueError(f"{m}: {k} does not match")
    return True


def _alive(pid: int) -> bool:
    """Whether a process with this id runs on this host. On Windows, where os.kill(pid, 0) would
    send a console control event, every lock is treated as held, and a stale one is removed by
    hand (`_Lock` says so)."""
    if os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _Lock:
    """An exclusive lock file next to the part; a second writer fails at once. A lock left by a
    process of this host that no longer runs is taken over, since its writes were whole datasets
    or a torn tail that `written` removes."""

    def __init__(self, path: Path) -> None:
        self.path = path.with_suffix(".lock")

    def _take(self) -> bool:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
        os.fsync(fd)
        os.close(fd)
        return True

    def __enter__(self) -> _Lock:
        if self._take():
            return self
        try:
            host, pid = self.path.read_text().split()
        except (OSError, ValueError):
            host, pid = "", "0"
        if host == socket.gethostname() and not _alive(int(pid)):
            self.path.unlink(missing_ok=True)
            if self._take():
                return self
        raise RuntimeError(f"{self.path} exists: another writer holds this part; if no run is "
                           "writing it, delete the lock file and start again")

    def __exit__(self, *exc: object) -> None:
        self.path.unlink(missing_ok=True)


def _job(args: tuple) -> tuple[tuple[int, int], list[dict]]:
    arm, i, j, r = args
    return (j, r), run_dataset(arm, i, j, r)


def run_part(arm: str, eps_index: int, out_dir: str | Path, workers: int = 1,
             jobs: list[tuple[int, int]] | None = None,
             log: Callable[[str], None] = print) -> bool:
    """Run the part's missing datasets, appending to ``out_dir/<part>.csv``; True when complete.
    ``jobs`` restricts the run to some (n index, replicate) pairs, for tests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{part_name(arm, eps_index)}.csv"
    if check_marker(path):
        return True
    want = part_jobs() if jobs is None else jobs
    with _Lock(path):
        have = written(path)
        todo = [(j, r) for j, r in want
                if (repr(float(N_GRID[j])), repr(float(r))) not in have]
        log(f"{path.name}: {len(have)} written, {len(todo)} to run")
        args = [(arm, eps_index, j, r) for j, r in todo]
        pool = None
        results: Iterator[tuple[tuple[int, int], list[dict]]]
        if workers > 1:
            from multiprocessing import get_context

            pool = get_context("spawn").Pool(workers)
            results = pool.imap_unordered(_job, args, chunksize=4)
        else:
            results = map(_job, args)
        new_file = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="") as fh:
            if new_file:
                fh.write(",".join(FIELDS) + "\n")
            for _, rows in results:
                validate_rows(arm, eps_index, rows)
                buf = io.StringIO()
                csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n").writerows(rows)
                fh.write(buf.getvalue())
                fh.flush()
                os.fsync(fh.fileno())
        if pool is not None:
            pool.close()
            pool.join()
        if len(written(path)) == len(want) and jobs is None:
            tmp = path.with_suffix(".done.tmp")
            tmp.write_text(json.dumps(marker(path), indent=1) + "\n")
            os.replace(tmp, path.with_suffix(".done"))
            return True
    return False
