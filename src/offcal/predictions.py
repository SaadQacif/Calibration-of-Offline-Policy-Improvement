"""Scoring of the T2 prediction (docs/derivations.md §3.3), fixed before the development study.

Every function takes the runner's rows (dicts, as written by scripts/dev_study.py) and returns the
quantities and verdicts the prediction names. Nothing here is tuned on study results.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np
from scipy import stats

from .runner import wilson
from .theory import ensemble_miss_rate

K = 10
Z95, Z80 = stats.norm.ppf(0.95), stats.norm.ppf(0.80)
SCORED_N = {"F1": (200, 5000), "F2": (50, 200, 1000, 5000), "F3": (200, 5000)}
EPS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)


def scored(row: dict) -> bool:
    """The cells the prediction is scored on: every cell of F2, F1 and F3 at n = 200 and 5,000."""
    return int(row["n"]) in SCORED_N.get(row["family"], ())


def cells(rows: Iterable[dict], method: str) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["method"] == method and scored(r):
            out[(r["family"], int(r["n"]), float(r["eps"]))].append(r)
    return dict(out)


def mean_sd(rs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble mean and standard deviation per dataset, recovered from the bounds at
    delta = 0.05 and 0.2 (the bound is mean - z sd)."""
    lb05 = np.array([float(r["lb_0.05"]) for r in rs])
    lb20 = np.array([float(r["lb_0.2"]) for r in rs])
    sd = (lb20 - lb05) / (Z95 - Z80)
    return lb05 + Z95 * sd, sd


def kappa_lambda(a: np.ndarray, sd: np.ndarray) -> tuple[float, float]:
    s_a = a.std(ddof=1)
    return float(np.sqrt(np.mean(sd**2)) / s_a), float(a.mean() / s_a)


def cell_summary(rs: list[dict]) -> dict:
    mean, sd = mean_sd(rs)
    truth = np.array([float(r["delta_true"]) for r in rs])
    a = mean - truth
    kappa, lam = kappa_lambda(a, sd)
    miss = np.array([float(r["lb_0.05"]) > float(r["delta_true"]) for r in rs])
    support = np.mean([str(r["cert_misses_support"]) in ("True", "1", "true") for r in rs])
    return dict(datasets=len(rs), misses=int(miss.sum()), bmr=float(miss.mean()), kappa=kappa,
                lam=lam, predicted=ensemble_miss_rate(kappa, lam, K, 0.05),
                support_missed=float(support), a=a, sd=sd, miss=miss)


def statement1(summaries: dict[tuple, dict]) -> dict:
    """Pooled over scored cells with kappa in [0.90, 1.00] and |lambda| <= 0.1, the Wilson 95%
    lower bound of the miss rate at delta = 0.05 exceeds 0.05. Needs at least 3 such cells."""
    acc = [s for s in summaries.values() if 0.90 <= s["kappa"] <= 1.00 and abs(s["lam"]) <= 0.1]
    if len(acc) < 3:
        return dict(verdict="not assessable", cells=len(acc))
    k = sum(s["misses"] for s in acc)
    n = sum(s["datasets"] for s in acc)
    lo, hi = wilson(k, n)
    return dict(verdict="holds" if lo > 0.05 else "fails", cells=len(acc), bmr=k / n,
                wilson=(lo, hi), predicted=float(np.mean([s["predicted"] for s in acc])))


def _bootstrap_sd(s: dict, rng: np.random.Generator, b: int) -> float:
    n = s["datasets"]
    idx = rng.integers(n, size=(b, n))
    a, sd = s["a"][idx], s["sd"][idx]
    s_a = a.std(axis=1, ddof=1)
    kappa = np.sqrt((sd**2).mean(axis=1)) / s_a
    lam = a.mean(axis=1) / s_a
    pred = stats.nct.sf(stats.norm.ppf(0.95) * kappa, K - 1, lam)
    return float((s["miss"][idx].mean(axis=1) - pred).std(ddof=1))


def statement2(summaries: dict[tuple, dict], b: int = 2000, seed: int = 20261227) -> dict:
    """In scored cells where the certification split misses the candidate's support in at most
    10% of datasets, the observed miss rate agrees with Proposition 4 at the cell's own kappa and
    lambda: the pooled standardised difference lies within +-2.576 and no cell's standardised
    difference exceeds the Bonferroni bound z_{1 - 0.005/m}. Standard errors come from a bootstrap
    over the cell's datasets, which carries both the binomial error and the error in kappa and
    lambda."""
    rng = np.random.default_rng(seed)
    use = {c: s for c, s in summaries.items() if s["support_missed"] <= 0.1}
    m = len(use)
    if m == 0:
        return dict(verdict="not assessable", cells=0)
    d = np.array([s["bmr"] - s["predicted"] for s in use.values()])
    se = np.array([_bootstrap_sd(s, rng, b) for s in use.values()])
    se = np.maximum(se, 1e-12)
    z_cells = d / se
    z_pool = d.sum() / np.sqrt((se**2).sum())
    bound = stats.norm.ppf(1 - 0.005 / m)
    ok = abs(z_pool) <= 2.576 and np.all(np.abs(z_cells) <= bound)
    return dict(verdict="holds" if ok else "fails", cells=m, z_pool=float(z_pool),
                max_abs_z=float(np.abs(z_cells).max()), bonferroni=float(bound),
                cell_z={c: float(z) for c, z in zip(use, z_cells, strict=True)})


def statement3(summaries: dict[tuple, dict]) -> dict:
    """The miss rate rises with coverage difficulty: a stratified Cochran-Armitage trend test over
    the index of eps (C* grows with eps in every development family), strata (family, n), is
    positive with one-sided p < 0.01."""
    strata: dict[tuple, list[tuple[int, int, int]]] = defaultdict(list)
    for (fam, n, eps), s in summaries.items():
        strata[(fam, n)].append((EPS.index(eps), s["misses"], s["datasets"]))
    t = v = 0.0
    for obs in strata.values():
        x = np.array([o[0] for o in obs], float)
        o = np.array([o[1] for o in obs], float)
        r = np.array([o_[2] for o_ in obs], float)
        p = o.sum() / r.sum()
        t += (x * (o - r * p)).sum()
        v += p * (1 - p) * ((r * x**2).sum() - (r * x).sum() ** 2 / r.sum())
    z = t / np.sqrt(v) if v > 0 else 0.0
    p_one = float(stats.norm.sf(z))
    return dict(verdict="holds" if p_one < 0.01 else "fails", z=float(z), p=p_one,
                strata=len(strata))


def statement4(indep: dict[tuple, dict], shared: dict[tuple, dict]) -> dict:
    """The shared-target ensemble misses more often than the independent one on the same
    datasets (one-sided exact McNemar test, p < 0.01), and its spread ratio kappa is below the
    independent one's in significantly more than half of the scored cells (one-sided sign test,
    p < 0.01)."""
    b = c = 0
    lower = 0
    for cell, s in indep.items():
        t = shared[cell]
        b += int(np.sum(t["miss"] & ~s["miss"]))
        c += int(np.sum(s["miss"] & ~t["miss"]))
        lower += t["kappa"] < s["kappa"]
    p_mc = float(stats.binom.sf(b - 1, b + c, 0.5)) if b + c else 1.0
    p_sign = float(stats.binom.sf(lower - 1, len(indep), 0.5))
    ok = p_mc < 0.01 and p_sign < 0.01
    return dict(verdict="holds" if ok else "fails", shared_only=b, independent_only=c,
                p_mcnemar=p_mc, kappa_lower_cells=lower, cells=len(indep), p_sign=p_sign)


def score(rows: list[dict]) -> dict:
    indep = {c: cell_summary(rs) for c, rs in cells(rows, "ensemble_independent").items()}
    shared = {c: cell_summary(rs) for c, rs in cells(rows, "ensemble_shared").items()}
    return dict(statement1=statement1(indep), statement2=statement2(indep),
                statement3=statement3(indep), statement4=statement4(indep, shared),
                cells={c: {k: v for k, v in s.items() if k not in ("a", "sd", "miss")}
                       for c, s in indep.items()})
