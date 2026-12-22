"""Time and memory of the exact routines (roadmap step 3 targets).

Builds a synthetic sparse MDP the size of tic-tac-toe (5,478 states, 9 actions, up to 9
successors per pair, gamma = 1, H = 9) and small dense MDPs, then reports median timings.
The real tic-tac-toe environment arrives in roadmap step 5; the numbers measured on it are in
docs/benchmarks.md.

Usage: python scripts/bench_exact.py
"""

import time
import tracemalloc

import numpy as np

from offcal.data import dataset_rng, sample_trajectories
from offcal.exact import occupancy, policy_value, policy_values, value_range
from offcal.mdp import FiniteMDP
from offcal.sparse import SparseMDP


def median_ms(f, reps=20):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(times))


def ttt_sized(seed=0):
    rng = np.random.default_rng(seed)
    S, A, K = 5478, 9, 9
    succ = rng.integers(S, size=(S, A, K))
    probs = rng.dirichlet(np.ones(K), size=(S, A))
    return SparseMDP.from_successors(succ, probs, rng.uniform(-1, 1, (S, A)),
                                     np.eye(S)[0], 1.0, 9)


def main():
    tracemalloc.start()
    m = ttt_sized()
    pi = np.full((m.n_states, m.n_actions), 1 / m.n_actions)
    tracemalloc.reset_peak()
    policy_value(m, pi)
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    print(f"sparse, tic-tac-toe size: {m.T.nnz} transitions, matrix {m.nbytes / 1e6:.2f} MB, "
          f"dense would need {8 * m.n_states**2 * m.n_actions / 1e9:.2f} GB")
    print(f"  policy_value      {median_ms(lambda: policy_value(m, pi)):8.1f} ms "
          f"(peak extra memory {peak:.1f} MB)")
    print(f"  value_range       {median_ms(lambda: value_range(m)):8.1f} ms")
    print(f"  occupancy         {median_ms(lambda: occupancy(m, pi)):8.1f} ms")
    t_sample = median_ms(lambda: sample_trajectories(m, pi, 1000, dataset_rng(0)), 5)
    print(f"  1,000 trajectories{t_sample:8.1f} ms")
    rng = np.random.default_rng(1)
    for S, K in ((20, 1000), (36, 1000), (100, 200)):
        d = FiniteMDP(rng.dirichlet(np.ones(S), size=(S, 4)), rng.random((S, 4)),
                      np.full(S, 1 / S), 0.9, 50)
        pis = rng.dirichlet(np.ones(4), size=(K, S))
        tb = median_ms(lambda d=d, pis=pis: policy_values(d, pis), 3)
        tl = median_ms(lambda d=d, pis=pis: [policy_value(d, p) for p in pis], 1)
        print(f"dense S={S}, {K} policies: batched {tb:.1f} ms, loop {tl:.1f} ms "
              f"({tl / tb:.1f}x)")


if __name__ == "__main__":
    main()
