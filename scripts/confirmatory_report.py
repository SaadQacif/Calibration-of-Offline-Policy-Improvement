"""Decisions and tables of the confirmatory study (PREREGISTRATION.md v1.0, §3), from its parts.

Investigation I: for each of G2 to G6, the independent-target ensemble's bound-miss rate at
delta = 0.05 over the datasets whose exact coverage is low (C* >= 10), with a Clopper-Pearson 95%
interval; a family is "above" if the lower end exceeds 0.10, "below" if the upper end is under
0.10, and unresolved otherwise. Supported if at least three families are above, rejected if at
least three are below, inconclusive otherwise.

Investigation I-b (secondary): the same classification of method 12, the simulation-calibrated
ensemble, on the low-coverage datasets of G2, G3 and G4; supported (its miss rate stays within the
tolerance) if at least two families are below, rejected if at least two are above.

Investigation II has two parts. II-a: method 6's miss rate on G4 over all 24,000 datasets (no
conditioning on coverage) is equivalent to 0.05 within 0.01 if its interval lies in [0.04, 0.06],
not equivalent if the interval lies wholly outside it, and unresolved otherwise. II-b: each
misspecified arm passes if its upper end is at most 0.10 and fails if its lower end exceeds 0.10;
II-b is supported if both arms pass, rejected if either fails, inconclusive otherwise. The power of
method 6 against the empirical-Bernstein and robust-model bounds on G4, with paired bootstrap
intervals (10,000 resamples, seed 0), is descriptive and decides nothing.

Every decision is computed with failures counted as no claim and again with failures counted as
misses; a decision that differs between the two is inconclusive (§7.4).

Usage: python scripts/confirmatory_report.py results/raw [--standin]
"""

import argparse
import csv
import glob
import math
from pathlib import Path

import numpy as np
from scipy import stats

from offcal import confirmatory as cf

TAU, DELTA, ETA, LOW = 0.10, 0.05, 0.01, 10.0


def cp(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def load(directory: Path, arm: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(directory / f"conf_{arm}_e*.csv"))):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                for k in ("eps", "n", "replicate", "draw", "cstar", "delta_true", "value_range",
                          "seconds", "lb_0.01", "lb_0.05", "lb_0.1", "lb_0.2"):
                    r[k] = float(r[k])
                r["failed"] = r["failed"] == "True"
                rows.append(r)
    return rows


def miss(r: dict, failures: str = "no_claim") -> bool:
    if r["failed"]:
        return failures == "claim"
    return r["lb_0.05"] > r["delta_true"]


def cert(r: dict) -> bool:
    return not r["failed"] and r["lb_0.05"] > 0


def rate(rs: list[dict], failures: str = "no_claim") -> tuple[int, int, float, float, float]:
    k = sum(miss(r, failures) for r in rs)
    lo, hi = cp(k, len(rs))
    return k, len(rs), (k / len(rs) if rs else float("nan")), lo, hi


def power(rs: list[dict]) -> float:
    big = [r for r in rs if r["delta_true"] >= 0.1 * r["value_range"]]
    return sum(cert(r) for r in big) / len(big) if big else float("nan")


def _bootstrap(stat, n: int, resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.empty(resamples)
    for start in range(0, resamples, 500):
        idx = rng.integers(0, n, size=(min(500, resamples - start), n))
        vals[start:start + len(idx)] = [stat(i) for i in idx]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def paired_power_interval(a: list[dict], b: list[dict]) -> tuple[float, float]:
    key = {(r["eps"], r["n"], r["replicate"]): r for r in b}
    pairs = [(r, key[(r["eps"], r["n"], r["replicate"])]) for r in a
             if r["delta_true"] >= 0.1 * r["value_range"]]
    if not pairs:
        return float("nan"), float("nan")
    d = np.array([float(cert(p)) - float(cert(q)) for p, q in pairs])
    return _bootstrap(lambda i: d[i].mean(), len(d))


def draw_clustered_interval(rs: list[dict]) -> tuple[float, float]:
    """Resample G3's MDP draws with all their datasets (§7.2); descriptive."""
    draws = sorted({int(r["draw"]) for r in rs})
    if not draws:
        return float("nan"), float("nan")
    k = np.array([sum(miss(r) for r in rs if int(r["draw"]) == d) for d in draws], dtype=float)
    m = np.array([sum(1 for r in rs if int(r["draw"]) == d) for d in draws], dtype=float)
    return _bootstrap(lambda i: k[i].sum() / m[i].sum(), len(draws))


def fmt(t: tuple) -> str:
    k, n, p, lo, hi = t
    return f"{p:.4f} [{lo:.4f}, {hi:.4f}] ({k} of {n})" if n else "no datasets"


def low(rs: list[dict]) -> list[dict]:
    return [r for r in rs if r["cstar"] >= LOW]


INV1_FAMILIES = ("G2", "G3", "G4", "G5", "G6")


def classify(rs: list[dict], failures: str) -> str:
    t = rate(rs, failures)
    return ("no datasets" if not t[1] else "above" if t[3] > TAU
            else "below" if t[4] < TAU else "unresolved")


def investigation_one(by: dict, failures: str) -> tuple[str, dict]:
    classes = {arm: classify(low(by[arm]["ensemble_independent"]), failures)
               for arm in INV1_FAMILIES}
    v, need = list(classes.values()), len(INV1_FAMILIES) // 2 + 1
    verdict = ("supported" if v.count("above") >= need else
               "rejected" if v.count("below") >= need else "inconclusive")
    return verdict, classes


def investigation_one_b(by: dict, failures: str) -> tuple[str, dict]:
    classes = {arm: classify(low(by[arm][cf.CALIBRATED]), failures)
               for arm in cf.CALIBRATED_ARMS}
    v = list(classes.values())
    verdict = ("supported" if v.count("below") >= 2 else
               "rejected" if v.count("above") >= 2 else "inconclusive")
    return verdict, classes


def investigation_two(by: dict, failures: str) -> tuple[str, str, dict]:
    t = rate(by["G4"]["posterior"], failures)
    a = ("supported" if DELTA - ETA <= t[3] and t[4] <= DELTA + ETA
         else "rejected" if t[4] < DELTA - ETA or t[3] > DELTA + ETA else "inconclusive")
    arms = {}
    for arm in ("G4c0.1", "G4c10"):
        u = rate(by[arm]["posterior"], failures)
        arms[arm] = ("passes" if u[4] <= 2 * DELTA else
                     "fails" if u[3] > 2 * DELTA else "unresolved")
    b = ("rejected" if "fails" in arms.values() else
         "supported" if all(x == "passes" for x in arms.values()) else "inconclusive")
    return a, b, arms


def _final(v1: str, v2: str) -> str:
    return v1 if v1 == v2 else "inconclusive"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--standin", action="store_true")
    a = ap.parse_args()
    d = Path(a.directory)
    name = (lambda arm: "S" + arm) if a.standin else (lambda arm: arm)
    data = {arm: load(d, name(arm)) for arm in cf.ARMS}
    by = {arm: {m: [r for r in rs if r["method"] == m] for m in cf.ALL_METHODS}
          for arm, rs in data.items()}
    label = "stand-in rehearsal" if a.standin else "confirmatory study"
    allrows = [r for rs in data.values() for r in rs]
    print(f"# Results of the {label}\n")
    print("Datasets per arm: " + ", ".join(f"{name(arm)} {len(by[arm]['posterior'])}"
                                            for arm in cf.ARMS) + ".")
    cpu = sum(r["seconds"] for r in allrows) / 3600
    print(f"Method time: {cpu:.2f} CPU-hours; GPU-hours: 0.\n")

    v1, classes = investigation_one(by, "no_claim")
    w1, classes_m = investigation_one(by, "claim")
    v1b, classes_b = investigation_one_b(by, "no_claim")
    w1b, classes_bm = investigation_one_b(by, "claim")
    v2a, v2b, arms = investigation_two(by, "no_claim")
    w2a, w2b, arms_m = investigation_two(by, "claim")
    print("## Decisions\n")
    print("| Decision | failures as no claim | failures as misses | verdict |")
    print("|---|---|---|---|")
    for lab, x, y in (("Investigation I", v1, w1), ("Investigation I-b, method 12", v1b, w1b),
                      ("Investigation II-a", v2a, w2a),
                      ("Investigation II-b", v2b, w2b)):
        print(f"| {lab} | {x} | {y} | **{_final(x, y)}** |")

    print("\n## Investigation I: the independent-target ensemble under low coverage\n")
    print("| Family | low-coverage miss rate at 0.05 | class | class, failures as misses | "
          "adequate-coverage miss rate |")
    print("|---|---|---|---|---|")
    for arm in INV1_FAMILIES:
        rs = by[arm]["ensemble_independent"]
        ok = [r for r in rs if r["cstar"] < LOW]
        print(f"| {name(arm)} | {fmt(rate(low(rs)))} | {classes[arm]} | {classes_m[arm]} | "
              f"{fmt(rate(ok))} |")
    print()
    for arm in ("G3", "G6"):
        lo, hi = draw_clustered_interval(low(by[arm]["ensemble_independent"]))
        print(f"{name(arm)}, draw-clustered bootstrap interval of the low-coverage miss rate "
              f"(descriptive): [{lo:.4f}, {hi:.4f}].")
    print("\n## Investigation I-b: the simulation-calibrated ensemble under low coverage\n")
    print("| Family | method 12 miss rate | class | class, failures as misses | method 7 on the "
          "same datasets | power, method 12 | power, method 7 |")
    print("|---|---|---|---|---|---|---|")
    for arm in cf.CALIBRATED_ARMS:
        r12 = low(by[arm][cf.CALIBRATED])
        keys = {(r["eps"], r["n"], r["replicate"]) for r in r12}
        r7 = [r for r in by[arm]["ensemble_independent"]
              if (r["eps"], r["n"], r["replicate"]) in keys]
        print(f"| {name(arm)} | {fmt(rate(r12))} | {classes_b[arm]} | {classes_bm[arm]} | "
              f"{fmt(rate(r7))} | {power(r12):.4f} | {power(r7):.4f} |")
    print()

    print("Every retained method, miss rate and power by coverage (delta = 0.05):\n")
    print("| Family | Method | miss rate, low | power, low | miss rate, adequate | "
          "power, adequate |")
    print("|---|---|---|---|---|---|")
    for arm in cf.ARMS:
        for m in cf.ALL_METHODS:
            rs = by[arm][m]
            if not rs:
                continue
            cells = []
            for grp in (low(rs), [r for r in rs if r["cstar"] < LOW]):
                cells += ([f"{rate(grp)[2]:.4f}", f"{power(grp):.4f}"] if grp else ["--", "--"])
            print(f"| {name(arm)} | {m} | " + " | ".join(cells) + " |")

    print("\n## Investigation II: the posterior bound, matched and misspecified priors\n")
    post = by["G4"]["posterior"]
    print(f"II-a, {name('G4')}: {fmt(rate(post))}; equivalence to 0.05 within 0.01: {v2a}.\n")
    for arm in ("G4c0.1", "G4c10"):
        print(f"II-b, {name(arm)}: {fmt(rate(by[arm]['posterior']))}; at most 0.10: "
              f"{arms[arm]} (failures as misses: {arms_m[arm]}).\n")
    for m in ("hcope_eb", "robust_model"):
        lo, hi = paired_power_interval(post, by["G4"][m])
        print(f"Power, posterior minus {m} on {name('G4')} (descriptive): "
              f"[{lo:.4f}, {hi:.4f}].\n")

    print("## Miss rate by cell, delta = 0.05\n")
    print("| Arm | Method | eps | " + " | ".join(f"n = {n}" for n in cf.N_GRID) + " |")
    print("|---|---|---|" + "---|" * len(cf.N_GRID))
    for arm in cf.ARMS:
        for m in cf.ALL_METHODS:
            if not by[arm][m]:
                continue
            for eps in cf.EPS_GRID:
                cells = []
                for n in cf.N_GRID:
                    rs = [r for r in by[arm][m] if r["eps"] == eps and r["n"] == n]
                    cells.append(f"{rate(rs)[2]:.3f}" if rs else "--")
                print(f"| {name(arm)} | {m} | {eps:g} | " + " | ".join(cells) + " |")

    print("\n## Failures and numerical exactness\n")
    for arm in cf.ARMS:
        for m in cf.ALL_METHODS:
            f = sum(r["failed"] for r in by[arm][m])
            if f:
                print(f"Failures, {name(arm)}, {m}: {f} of {len(by[arm][m])}.")
    print(f"Failed rows: {sum(r['failed'] for r in allrows)} of {len(allrows)}.")
    close = sum(1 for r in allrows if not r["failed"] and math.isfinite(r["lb_0.05"])
                and abs(r["lb_0.05"] - r["delta_true"]) <= 1e-12 * r["value_range"])
    ties = sum(1 for arm in ("G4", "G4c0.1", "G4c10") for r in by[arm]["posterior"]
               if not r["failed"] and r["lb_0.05"] == r["delta_true"])
    print(f"Bounds at delta = 0.05 within 1e-12 of the value range of the truth: {close}.")
    print(f"Posterior bounds on the G4 arms equal to the truth: {ties}.")


if __name__ == "__main__":
    main()
