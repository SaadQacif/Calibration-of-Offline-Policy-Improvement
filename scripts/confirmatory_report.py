"""Decisions and tables of the confirmatory study (PREREGISTRATION.md v1.0, §3), from its parts.

Investigation I: for each of G2, G3 and G4, the independent-target ensemble's bound-miss rate at
delta = 0.05 over the datasets whose exact coverage is low (C* >= 10), with a Clopper-Pearson 95%
interval; a family is "above" if the lower end exceeds 0.10, "below" if the upper end is under
0.10, and unresolved otherwise. Supported if at least two families are above, rejected if at least
two are below, inconclusive otherwise.

Investigation II has two parts. II-a: method 6's miss rate on G4 over all 24,000 datasets (no
conditioning on coverage) is equivalent to 0.05 within 0.01 if its interval lies in [0.04, 0.06],
not equivalent if the interval lies wholly outside it, and unresolved otherwise. II-b: each
misspecified arm passes if its upper end is at most 0.10 and fails if its lower end exceeds 0.10;
II-b is supported if both arms pass, rejected if either fails, inconclusive otherwise. The power of
method 6 against the empirical-Bernstein and robust-model bounds on G4, with paired bootstrap
intervals (10,000 resamples, seed 0), is descriptive and decides nothing.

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


def paired_power_interval(a: list[dict], b: list[dict], seed: int = 0) -> tuple[float, float]:
    key = {(r["eps"], r["n"], r["replicate"]): r for r in b}
    pairs = [(r, key[(r["eps"], r["n"], r["replicate"])]) for r in a
             if r["delta_true"] >= 0.1 * r["value_range"]]
    if not pairs:
        return float("nan"), float("nan")
    x = np.array([cert(p) for p, _ in pairs], dtype=float)
    y = np.array([cert(q) for _, q in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(10_000, len(x)))
    diffs = x[idx].mean(axis=1) - y[idx].mean(axis=1)
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def fmt(t: tuple) -> str:
    k, n, p, lo, hi = t
    return f"{p:.4f} [{lo:.4f}, {hi:.4f}] ({k} of {n})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--standin", action="store_true")
    a = ap.parse_args()
    d = Path(a.directory)
    name = (lambda arm: "S" + arm) if a.standin else (lambda arm: arm)
    data = {arm: load(d, name(arm)) for arm in cf.ARMS}
    by = {arm: {m: [r for r in rs if r["method"] == m] for m in cf.METHODS}
          for arm, rs in data.items()}
    label = "stand-in rehearsal" if a.standin else "confirmatory study"
    print(f"# Results of the {label}\n")
    print("Datasets per arm: " + ", ".join(f"{name(arm)} {len(by[arm]['posterior'])}"
                                            for arm in cf.ARMS) + ".\n")

    print("## Investigation I: the independent-target ensemble under low coverage\n")
    print("| Family | low-coverage miss rate at 0.05 | class | adequate-coverage miss rate |")
    print("|---|---|---|---|")
    classes = []
    for arm in ("G2", "G3", "G4"):
        rs = by[arm]["ensemble_independent"]
        low = [r for r in rs if r["cstar"] >= LOW]
        ok = [r for r in rs if r["cstar"] < LOW]
        t = rate(low)
        c = "above" if t[3] > TAU else "below" if t[4] < TAU else "unresolved"
        classes.append(c)
        print(f"| {name(arm)} | {fmt(t)} | {c} | {fmt(rate(ok)) if ok else '--'} |")
    above, below = classes.count("above"), classes.count("below")
    verdict = "supported" if above >= 2 else "rejected" if below >= 2 else "inconclusive"
    print(f"\nInvestigation I is **{verdict}** ({above} above, {below} below).\n")

    print("Every retained method, miss rate and power by coverage (delta = 0.05):\n")
    print("| Family | Method | miss rate, low | power, low | miss rate, adequate | "
          "power, adequate |")
    print("|---|---|---|---|---|---|")
    for arm in ("G2", "G3", "G4"):
        for m in cf.METHODS:
            rs = by[arm][m]
            low = [r for r in rs if r["cstar"] >= LOW]
            ok = [r for r in rs if r["cstar"] < LOW]
            cells = []
            for grp in (low, ok):
                cells += ([f"{rate(grp)[2]:.4f}", f"{power(grp):.4f}"] if grp else ["--", "--"])
            print(f"| {name(arm)} | {m} | " + " | ".join(cells) + " |")

    print("\n## Investigation II: the posterior bound, matched and misspecified priors\n")
    post = by["G4"]["posterior"]
    t = rate(post)
    matched = ("passes" if DELTA - ETA <= t[3] and t[4] <= DELTA + ETA
               else "fails" if t[4] < DELTA - ETA or t[3] > DELTA + ETA else "inconclusive")
    print(f"Matched arm ({name('G4')}): {fmt(t)}, equivalence to 0.05 within 0.01 "
          f"**{matched}**.\n")
    mis = []
    for arm in ("G4c0.1", "G4c10"):
        t = rate(by[arm]["posterior"])
        v = "passes" if t[4] <= 2 * DELTA else "fails" if t[3] > 2 * DELTA else "inconclusive"
        mis.append(v)
        print(f"Misspecified arm {name(arm)}: {fmt(t)}, at most 0.10 **{v}**.\n")
    v2a = {"passes": "supported", "fails": "rejected"}.get(matched, "inconclusive")
    v2b = ("rejected" if "fails" in mis else
           "supported" if all(x == "passes" for x in mis) else "inconclusive")
    print(f"Investigation II-a (calibration under the prior) is **{v2a}**; II-b (miss rate at "
          f"most 0.10 under both misspecified priors) is **{v2b}**.\n")
    for m in ("hcope_eb", "robust_model"):
        lo, hi = paired_power_interval(post, by["G4"][m])
        print(f"Power, posterior minus {m} on {name('G4')} (descriptive): [{lo:.4f}, {hi:.4f}].\n")
    ties = sum(1 for r in post if not r["failed"] and r["lb_0.05"] == r["delta_true"])
    print(f"Datasets of {name('G4')} whose posterior bound equals the truth exactly: {ties}.\n")

    print("## Failures, sensitivity and numerical exactness\n")
    allrows = [r for rs in data.values() for r in rs]
    fails = sum(r["failed"] for r in allrows)
    print(f"Failed rows: {fails} of {len(allrows)}.")
    for arm in ("G2", "G3", "G4"):
        rs = [r for r in by[arm]["ensemble_independent"] if r["cstar"] >= LOW]
        print(f"{name(arm)}, ensemble low coverage, failures counted as misses: "
              f"{fmt(rate(rs, 'claim'))}")
    close = sum(1 for r in allrows if not r["failed"] and math.isfinite(r["lb_0.05"])
                and abs(r["lb_0.05"] - r["delta_true"]) <= 1e-12 * r["value_range"])
    print(f"Bounds at delta = 0.05 within 1e-12 of the value range of the truth: {close}.")


if __name__ == "__main__":
    main()
