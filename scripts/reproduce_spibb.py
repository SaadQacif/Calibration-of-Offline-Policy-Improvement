"""Rerun the gridworld benchmark of Laroche, Trichelair and Tachet des Combes (2019), Section 3.1,
with this repository's Pi_b-SPIBB, and print mean and 1%-CVaR of the true performance.

Settings follow their public code: unseen pairs end the episode in the model, pairs with
N(s, a) <= N_wedge are bootstrapped (the paper says < N_wedge; both are run), datasets of
10 to 2,000 episodes from the start state, N_wedge in {5, 20}. The paper repeats each setting
100,000 times; --reps sets the number here (default 2,000), so the 1%-CVaR is the mean of the
worst 20 runs.

Usage: python scripts/reproduce_spibb.py [--reps 2000]
"""

import argparse

import numpy as np

from offcal.anchors import (
    GAMMA,
    sample_episodes,
    spibb_baseline_policy,
    spibb_gridworld,
    spibb_problem,
)
from offcal.data import dataset_rng
from offcal.trackb import discounted_values, mle_model, pi_b_spibb

SIZES = (10, 20, 50, 100, 200, 500, 1000, 2000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    args = ap.parse_args()
    P, R = spibb_gridworld()
    pi_b = spibb_baseline_policy()
    pr = spibb_problem(pi_b)
    base = discounted_values(P, R, pi_b, GAMMA)[0][0]
    print(f"baseline {base:.4f}; reps per setting {args.reps}\n")
    print("| episodes | N∧ | bootstrapped if | mean | 1%-CVaR | share below baseline |")
    print("|---|---|---|---|---|---|")
    for n in SIZES:
        perf = {(nw, strict): [] for nw in (5, 20) for strict in (True, False)}
        for r in range(args.reps):
            counts = sample_episodes(P, pi_b, n, dataset_rng(2019, n, r))
            Ph, Rh = mle_model(pr, counts, "terminal")
            n_sa = counts.sum(axis=2)
            for nw, strict in perf:
                pi = pi_b_spibb(Ph, Rh, pi_b, pr.valid, n_sa, nw, GAMMA, strict)
                perf[(nw, strict)].append(discounted_values(P, R, pi, GAMMA)[0][0])
        for (nw, strict), v in perf.items():
            v = np.sort(v)
            cvar = v[: max(1, len(v) // 100)].mean()
            rule = "N ≤ N∧ (code)" if strict else "N < N∧ (paper)"
            print(f"| {n} | {nw} | {rule} | {v.mean():.4f} | {cvar:.4f} | "
                  f"{np.mean(v < base):.3f} |", flush=True)


if __name__ == "__main__":
    main()
