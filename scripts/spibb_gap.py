"""Test the possible causes of the one SPIBB gridworld result not reproduced (docs/anchors.md):
with N_wedge = 20 and 20 episodes some returned policies are worse than the baseline.

Each variant changes one thing from the rerun in scripts/reproduce_spibb.py, on the same
datasets: the bootstrapping rule, the model of unseen pairs, how equal Q-values are broken, and
the public code's own loop (argmax every iteration, stop when Q stops changing). For each it prints
the share of policies worse than the baseline, the 1%-CVaR with a bootstrap interval, and the
1%-CVaR on the paper's normalised scale (rho - rho_b) / (rho* - rho_b), the scale of its Figure 1.

Usage: python scripts/spibb_gap.py [--reps 20000] [--episodes 20] [--n-wedge 20]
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


def code_loop(P, R, pi_b, trusted, gamma, order=None):
    """The public code's Pi_b-SPIBB loop: argmax over trusted actions every iteration (first index
    on ties, or the reversed order), stopping once Q changes by at most 1e-9 or after 1,000."""
    S, A = pi_b.shape
    base = np.where(trusted, 0.0, pi_b)
    pi, q, old = pi_b.copy(), np.zeros((S, A)), np.ones((S, A))
    for _ in range(1000):
        if np.linalg.norm(q - old) <= 1e-9:
            break
        old = q
        q = discounted_values(P, R, pi, gamma)[1]
        pi = base.copy()
        for s in range(S):
            idx = np.flatnonzero(trusted[s])
            if idx.size:
                if order == "last":
                    idx = idx[::-1]
                pi[s, idx[np.argmax(q[s, idx])]] = 1 - base[s].sum()
    return pi


def cvar(v, rng, b=2000):
    k = max(1, len(v) // 100)
    point = np.sort(v)[:k].mean()
    boot = [np.sort(rng.choice(v, len(v)))[:k].mean() for _ in range(b)]
    return point, *np.percentile(boot, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--n-wedge", type=float, default=20)
    args = ap.parse_args()
    P, R = spibb_gridworld()
    pi_b = spibb_baseline_policy()
    pr = spibb_problem(pi_b)
    rho_b = discounted_values(P, R, pi_b, GAMMA)[0][0]
    pi_opt = pi_b_spibb(P, R, pi_b, pr.valid, np.full((25, 4), 1e9), 0, GAMMA)
    rho_star = discounted_values(P, R, pi_opt, GAMMA)[0][0]
    nw = args.n_wedge
    variants = {
        "rerun (N < N∧ bootstrapped, unseen terminal)": [],
        "code's rule, N ≤ N∧ bootstrapped": [],
        "unseen pairs self-loop": [],
        "code's loop, ties to first action": [],
        "code's loop, ties to last action": [],
    }
    keys = list(variants)
    for r in range(args.reps):
        counts = sample_episodes(P, pi_b, args.episodes, dataset_rng(2019, args.episodes, r))
        n_sa = counts.sum(axis=2)
        Ph, Rh = mle_model(pr, counts, "terminal")
        Ps, Rs = mle_model(pr, counts, "self_loop")
        pols = [pi_b_spibb(Ph, Rh, pi_b, pr.valid, n_sa, nw, GAMMA),
                pi_b_spibb(Ph, Rh, pi_b, pr.valid, n_sa, nw, GAMMA, strict=True),
                pi_b_spibb(Ps, Rs, pi_b, pr.valid, n_sa, nw, GAMMA),
                code_loop(Ph, Rh, pi_b, n_sa > nw, GAMMA),
                code_loop(Ph, Rh, pi_b, n_sa > nw, GAMMA, "last")]
        for key, pi in zip(keys, pols, strict=True):
            variants[key].append(discounted_values(P, R, pi, GAMMA)[0][0])
    rng = np.random.default_rng(0)
    print(f"rho_b {rho_b:.5f}, rho* {rho_star:.5f}; {args.reps} datasets of {args.episodes} "
          f"episodes, N∧ = {nw:g}\n")
    print("| variant | below baseline | 1%-CVaR [95% interval] | normalised 1%-CVaR | "
          "below by > 5% of ρ* − ρ_b |")
    print("|---|---|---|---|---|")
    for key, v in variants.items():
        v = np.asarray(v)
        c, lo, hi = cvar(v, rng)
        norm = (c - rho_b) / (rho_star - rho_b)
        deep = np.mean(v < rho_b - 0.05 * (rho_star - rho_b))
        print(f"| {key} | {np.mean(v < rho_b - 1e-12):.4f} | {c:.4f} [{lo:.4f}, {hi:.4f}] | "
              f"{norm:+.3f} | {deep:.4f} |", flush=True)


if __name__ == "__main__":
    main()
