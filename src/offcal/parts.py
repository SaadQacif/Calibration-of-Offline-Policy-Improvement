"""The study's runs as named parts that can be run anywhere, in parallel, and resumed.

A part is one result file: for example ``dev_L1_e1`` (the linear family at the second behaviour
mix, every method, 4,000 datasets) or ``abl_gamma0.8_F2``. Each part lists its jobs (one dataset
each) and the methods and runner options that the scripts in ``scripts/`` use for it, so a part
run here gives the same rows as the script that defines it (``tests/test_parts.py``).

``run_part`` appends the rows of each finished dataset to the part's CSV in one write and, when
started again, skips the datasets already written, so a run cut off by a time limit loses at most
the datasets in progress. When every job is written it writes ``<part>.done`` with the canonical
digest of the file (``offcal.reproduce``).
"""

from __future__ import annotations

import csv
import io
import os
import time
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

EPS_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
N_GRID = (50, 200, 1000, 5000)
N_WEDGE = 5.0
KEY = ("eps", "n", "replicate")


@dataclass(frozen=True)
class Part:
    name: str
    family: str
    eps_indices: tuple[int, ...]
    replicates: tuple[int, ...]
    methods: str  # a key of METHOD_SETS
    options: dict = field(default_factory=dict)

    def jobs(self) -> list[tuple[int, int, int]]:
        """(eps index, n index, replicate) of every dataset of the part."""
        return [(e, j, r) for e in self.eps_indices for j in range(len(N_GRID))
                for r in self.replicates]


class _Skip:
    """Holds a position in the method list, so that later methods keep their random streams."""

    name = "skip"

    def lower_bounds(self, problem, cert, data, pi_c, deltas, rng):
        import numpy as np

        return np.full(len(deltas), -np.inf)


def _methods(key: str) -> list:
    from .certifiers import (
        DirichletPosterior,
        HCOPEBernstein,
        HCOPEStudentT,
        WISBootstrap,
        track_a_methods,
    )
    from .constructive import SimulationCalibratedEnsemble, UniformRobustCertificate
    from .linear import BootstrapFQE
    from .trackb import SPIBB

    if key == "study":  # scripts/dev_study.py on F1 to F3
        return track_a_methods() + [SPIBB(n_wedge=N_WEDGE)]
    if key == "study_l1":  # scripts/dev_study.py on L1
        return track_a_methods() + [SPIBB(n_wedge=N_WEDGE), BootstrapFQE(),
                                    UniformRobustCertificate()]
    if key == "robust_uniform":
        return [UniformRobustCertificate()]
    if key == "ensemble_calibrated":
        return [SimulationCalibratedEnsemble()]
    if key == "track_a":
        return track_a_methods()
    if key.startswith("posterior_a"):
        a = float(key[len("posterior_a"):])
        return [_Skip()] * 4 + [DirichletPosterior(alpha0=a, name=f"posterior_a{a:g}")]
    if key == "is_methods":
        return [HCOPEStudentT(), HCOPEBernstein(), WISBootstrap()]
    raise ValueError(key)


ALL = tuple(range(1000))
EVERY_FIFTH = tuple(range(0, 1000, 5))


def _registry() -> dict[str, Part]:
    parts: dict[str, Part] = {}
    for f in ("F1", "F3"):
        parts[f"dev_{f}"] = Part(f"dev_{f}", f, tuple(range(6)), ALL, "study")
    for e in range(6):
        parts[f"dev_F2_e{e}"] = Part(f"dev_F2_e{e}", "F2", (e,), ALL, "study")
        parts[f"dev_L1_e{e}"] = Part(f"dev_L1_e{e}", "L1", (e,), ALL, "study_l1")
    for f in ("F1", "F2", "F3"):
        parts[f"ext_robust_uniform_{f}"] = Part(f"ext_robust_uniform_{f}", f, tuple(range(6)),
                                                ALL, "robust_uniform")
    for f in ("F1", "F2", "F3", "L1"):
        parts[f"ext_ensemble_calibrated_{f}"] = Part(
            f"ext_ensemble_calibrated_{f}", f, tuple(range(6)), EVERY_FIFTH,
            "ensemble_calibrated")
    ablations: dict[str, tuple[str, dict]] = {
                 "noise": ("is_methods", {"reward_noise": 0.1}),
                 "alpha0.1": ("posterior_a0.1", {}), "alpha10": ("posterior_a10", {}),
                 "reuse": ("track_a", {"split": False}),
                 "gamma0.8": ("study", {"gamma": 0.8}), "gamma0.95": ("study", {"gamma": 0.95})}
    for a, (methods, options) in ablations.items():
        for f in ("F1", "F2", "F3"):
            parts[f"abl_{a}_{f}"] = Part(f"abl_{a}_{f}", f, tuple(range(6)), EVERY_FIFTH,
                                         methods, options)
    return parts


PARTS = _registry()

# what is left after the CPU runs of 2026-12-27, in the order to run it
REMAINING = tuple(
    [f"dev_L1_e{e}" for e in range(1, 6)]
    + [f"abl_{a}_{f}" for a in ("noise", "alpha0.1", "alpha10", "reuse", "gamma0.8",
                                "gamma0.95") for f in ("F1", "F2", "F3")]
    + [f"ext_ensemble_calibrated_{f}" for f in ("F1", "F2", "F3", "L1")]
)


def run_job(part: Part, job: tuple[int, int, int]) -> list[dict]:
    from .runner import run_dataset

    e, j, r = job
    rows = run_dataset(part.family, e, EPS_GRID[e], j, N_GRID[j], r, 1000,
                       _methods(part.methods), **part.options)
    rows = [row for row in rows if row["method"] != "skip"]
    if part.name.startswith("abl_"):
        rows = [dict(row, ablation=part.name.split("_")[1]) for row in rows]
    return rows


def _job_key(e: int, j: int, r: int) -> tuple[str, str, str]:
    return (repr(EPS_GRID[e]), repr(float(N_GRID[j])), repr(float(r)))


def _row_key(row: dict) -> tuple[str, str, str]:
    return tuple(repr(float(row[k])) for k in KEY)  # type: ignore[return-value]


def expected_methods(part: Part) -> tuple[str, ...]:
    """The method names that every dataset of the part writes one row for."""
    return tuple(m.name for m in _methods(part.methods) if not isinstance(m, _Skip))


def done_jobs(path: Path, expected: Collection[str]) -> set[tuple[str, str, str]]:
    """Keys of the datasets fully written in the file: those with exactly one row for each
    method in ``expected``. A write cut off by a crash can leave a torn last line and, before it,
    only some of the last dataset's rows; both are removed from the file, so every dataset left in
    it is complete. A dataset with two rows for one method cannot come from a correct run and
    raises an error rather than being dropped. The file is rewritten byte for byte (newline=""),
    so that on Windows its line endings stay as the csv writer made them."""
    want = sorted(expected)
    if len(set(want)) != len(want):
        raise ValueError(f"expected methods are not distinct: {want}")
    if not path.exists() or path.stat().st_size == 0:
        return set()
    data = path.read_bytes()
    torn = not data.endswith(b"\n")
    if torn:
        data = data[: data.rfind(b"\n") + 1]
    lines = data.decode().splitlines(keepends=True)
    if len(lines) <= 1:
        path.write_text("".join(lines), newline="")
        return set()
    rows = list(csv.DictReader(io.StringIO("".join(lines))))
    methods: dict[tuple[str, str, str], list[str]] = {}
    for r in rows:
        methods.setdefault(_row_key(r), []).append(r["method"])
    for k, ms in methods.items():
        if len(set(ms)) != len(ms):
            raise ValueError(f"{path}: dataset {k} has duplicate rows for {sorted(ms)}")
    keep = {k for k, ms in methods.items() if sorted(ms) == want}
    if len(keep) < len(methods) or torn:
        body = [line for line, r in zip(lines[1:], rows, strict=True) if _row_key(r) in keep]
        path.write_text(lines[0] + "".join(body), newline="")
    return keep


def check_done(part: Part, out_dir: str | Path = "results/raw") -> bool:
    """True when the part's .done marker exists and names the canonical digest of its file; an
    existing marker that does not match the file raises an error."""
    from .reproduce import file_digest

    out = Path(out_dir)
    marker = out / f"{part.name}.done"
    if not marker.exists():
        return False
    want = marker.read_text().strip()
    have = f"canonical:{file_digest(out / f'{part.name}.csv')}"
    if want != have:
        raise ValueError(f"{marker} says {want} but the file's digest is {have}")
    return True


def _init_worker(env: dict, counter) -> None:
    """Give each worker the parent's settings and, with several GPUs, the next GPU in turn."""
    os.environ.update(env)
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    os.environ["OFFCAL_CUDA_DEVICE"] = str(index % max(int(env.get("OFFCAL_N_GPU", "1")), 1))


def _work(args):
    part, job = args
    return job, run_job(part, job)


def run_part(part: Part | str, out_dir: str | Path = "results/raw", workers: int = 1,
             deadline: float | None = None,
             log: Callable[[str], None] = print) -> bool:
    """Run the part's missing jobs, appending to ``out_dir/<name>.csv``; returns True when the
    part is complete. Stops cleanly, with every finished dataset written, once ``deadline``
    (a ``time.time()`` value) has passed."""
    from .reproduce import file_digest

    part = PARTS[part] if isinstance(part, str) else part
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{part.name}.csv"
    done_marker = out / f"{part.name}.done"
    if check_done(part, out):
        return True
    expected = expected_methods(part)
    have = done_jobs(path, expected)
    todo = [job for job in part.jobs() if _job_key(*job) not in have]
    from . import backend

    backend.name.cache_clear()  # the setting may have changed since the last part
    backend.device.cache_clear()
    with (out / f"{part.name}.backend").open("a") as fh:  # one line per session that ran it
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC  "
                 f"{backend.describe()}  workers={workers}  start={len(have)}\n")
    log(f"{part.name}: {len(have)} of {len(part.jobs())} datasets already written, "
        f"{len(todo)} to run")
    header = None
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="") as fh:
            header = next(csv.reader(fh))
    t0 = time.time()
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("OFFCAL_", "OMP_")) and k != "OFFCAL_CUDA_DEVICE"}

    def results() -> Iterator:
        if workers <= 1:
            for job in todo:
                yield job, run_job(part, job)
            return
        ctx = get_context("spawn")  # safe with CUDA in the workers
        counter = ctx.Value("i", 0)
        with ctx.Pool(workers, initializer=_init_worker, initargs=(env, counter)) as pool:
            yield from pool.imap_unordered(_work, [(part, job) for job in todo], chunksize=1)

    finished = 0
    with path.open("a", newline="") as fh:
        for _, rows in results():
            if header is None:
                header = list(rows[0]) + (["rho_delta_true"] if "rho_delta_true" not in rows[0]
                                          else [])
                fh.write(",".join(header) + "\n")
            buf = io.StringIO()
            csv.DictWriter(buf, fieldnames=header, extrasaction="ignore").writerows(rows)
            fh.write(buf.getvalue())
            fh.flush()
            finished += 1
            if finished % 200 == 0:
                rate = finished / (time.time() - t0)
                log(f"{part.name}: {len(have) + finished} of {len(part.jobs())} datasets, "
                    f"{rate:.2f} per second")
            if deadline is not None and time.time() > deadline:
                log(f"{part.name}: stopping at the deadline; finished datasets are saved")
                return False
    if len(done_jobs(path, expected)) == len(part.jobs()):
        done_marker.write_text(f"canonical:{file_digest(path)}\n")
        log(f"{part.name}: complete, {time.time() - t0:.0f} s")
        return True
    return False


def kind(part: Part | str) -> str:
    """The method set of a part: parts of one kind cost the same per dataset on a backend."""
    return (PARTS[part] if isinstance(part, str) else part).methods


def uses_batched_values(key: str) -> bool:
    """Whether a method set spends its time in the batched evaluation that a GPU can take."""
    return key in ("study", "study_l1", "track_a") or key.startswith("posterior_a")


def time_backends(part: Part | str, backends: tuple[str, ...], workers: int,
                  per_n: int = 6, scratch: str | Path = "/tmp/offcal_timing") -> dict:
    """Datasets per second of ``part`` on each backend, from ``per_n`` datasets at each sample
    size (the cost grows with n), run with ``workers`` processes into a scratch folder that is
    then discarded. The rows are the part's own, so the timing is that of the real work."""
    import shutil

    part = PARTS[part] if isinstance(part, str) else part
    e = part.eps_indices[-1]
    reps = part.replicates[:per_n]
    sample = Part(f"timing_{part.name}", part.family, (e,), reps, part.methods, part.options)
    rates = {}
    saved = os.environ.get("OFFCAL_BACKEND")
    for b in backends:
        out = Path(scratch) / b
        shutil.rmtree(out, ignore_errors=True)
        os.environ["OFFCAL_BACKEND"] = b
        t0 = time.time()
        run_part(sample, out, workers, log=lambda s: None)
        rates[b] = len(sample.jobs()) / (time.time() - t0)
        shutil.rmtree(out, ignore_errors=True)
    if saved is None:
        os.environ.pop("OFFCAL_BACKEND", None)
    else:
        os.environ["OFFCAL_BACKEND"] = saved
    return rates
