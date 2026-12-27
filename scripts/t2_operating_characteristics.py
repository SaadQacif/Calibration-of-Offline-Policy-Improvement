"""Operating characteristics of the four statements of the T2 prediction (docs/derivations.md
§3.3), computed with the scoring code itself (offcal.predictions) on simulated cells.

Cells follow the Gaussian model of Proposition 4 with R = 1,000 datasets each, so "the theory is
right" means exactly that model; two ways for it to be wrong are simulated: heavier tails (the
ensemble mean's error is t with 4 degrees of freedom, rescaled to the same standard deviation)
and a shift (each miss probability raised by 0.02). The bootstrap of statement 2 uses 300
resamples here instead of the 2,000 of the real scoring, to keep the run short.

Usage: python scripts/t2_operating_characteristics.py [--sims 200]
"""

import argparse

import numpy as np
from scipy import stats

from offcal import predictions as P
from offcal.theory import ensemble_miss_rate

R, K = 1000, 10
Z = stats.norm.ppf(0.95)


def sim_cell(rng, kappa, lam, tails="normal", shift=0.0):
    if tails == "normal":
        a = rng.normal(lam, 1.0, R)
    else:
        a = lam + rng.standard_t(4, R) / np.sqrt(2.0)  # variance of t_4 is 2
    sd = kappa * np.sqrt(rng.chisquare(K - 1, R) / (K - 1))
    miss = a > Z * sd
    if shift:
        miss |= rng.random(R) < shift
    k_hat, l_hat = P.kappa_lambda(a, sd)
    return dict(datasets=R, misses=int(miss.sum()), bmr=float(miss.mean()), kappa=k_hat,
                lam=l_hat, predicted=ensemble_miss_rate(k_hat, l_hat, K, 0.05),
                support_missed=0.0, a=a, sd=sd, miss=miss)


def s2_rate(rng, sims, m, **kw):
    ok = 0
    for i in range(sims):
        cells = {(i, j): sim_cell(rng, rng.uniform(0.85, 1.0), rng.uniform(-0.15, 0.15), **kw)
                 for j in range(m)}
        ok += P.statement2(cells, b=300, seed=i)["verdict"] == "holds"
    return ok / sims


def s1_rate(true_p, m):
    n = m * R
    x = np.arange(n + 1)
    lo = np.array([P.wilson(int(k), n)[0] for k in x])
    return float(stats.binom.pmf(x, n, true_p)[lo > 0.05].sum())


def s3_rate(rng, sims, slope):
    ok = 0
    for _ in range(sims):
        cells = {}
        for s in range(8):
            for e, eps in enumerate(P.EPS):
                k = rng.binomial(R, 0.08 + slope * e)
                cells[(f"S{s}", 0, eps)] = dict(misses=int(k), datasets=R)
        ok += P.statement3(cells)["verdict"] == "holds"
    return ok / sims


def s4_rate(rng, sims, p_indep, p_shared, m=48):
    ok = 0
    for _ in range(sims):
        ind, sh = {}, {}
        for j in range(m):
            u = rng.random(R)
            mi, ms = u < p_indep, rng.random(R) < p_shared
            ind[j] = dict(miss=mi, kappa=rng.normal(0.95, 0.03))
            sh[j] = dict(miss=ms, kappa=rng.normal(0.95 if p_shared == p_indep else 0.4, 0.03))
        ok += P.statement4(ind, sh)["verdict"] == "holds"
    return ok / sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(1)
    print("statement 1, Pr(holds) when pooled over m accurate cells:")
    for m in (3, 10, 20):
        print(f"  m = {m:2d}: true 0.0756 -> {s1_rate(0.0756, m):.3f}, true 0.06 -> "
              f"{s1_rate(0.06, m):.3f}, true 0.05 -> {s1_rate(0.05, m):.3f}")
    print("statement 2, Pr(holds) with m cells:")
    for m in (10, 24, 48):
        print(f"  m = {m:2d}: theory right {s2_rate(rng, args.sims, m):.3f}, heavier tails "
              f"{s2_rate(rng, args.sims, m, tails='t4'):.3f}, shift +0.02 "
              f"{s2_rate(rng, args.sims, m, shift=0.02):.3f}")
    print("statement 3, Pr(holds) over 8 strata of 6 cells:")
    for slope in (0.0, 0.002, 0.005, 0.01):
        print(f"  rise per eps step {slope:.3f}: {s3_rate(rng, args.sims * 5, slope):.3f}")
    print("statement 4, Pr(holds) over 48 cells:")
    for pi, ps in ((0.08, 0.08), (0.08, 0.09), (0.08, 0.30)):
        print(f"  independent {pi:.2f}, shared {ps:.2f}: {s4_rate(rng, args.sims, pi, ps):.3f}")


if __name__ == "__main__":
    main()
