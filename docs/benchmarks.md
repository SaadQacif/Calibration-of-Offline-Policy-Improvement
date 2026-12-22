# Benchmarks

Machine: 4-core cloud container, Python 3.13, numpy 2.5, scipy 1.18. Medians over repeated
calls. Reproduce the synthetic numbers with `python scripts/bench_exact.py`.

## Roadmap step 3 targets (2026-12-22)

Target: tic-tac-toe evaluates in under 50 ms and under 200 MB; batched results equal the loop
to 1e-12.

**Tic-tac-toe vs the uniform random opponent** (5,478 states, 9 actions, γ = 1, H = 9, built
from the earlier ttt_research game graph as a sparse MDP; the environment itself is added to this
repository in roadmap step 5):

| Quantity | Dense `FiniteMDP` (Dec 18) | Sparse `SparseMDP` |
|---|---|---|
| Transition storage | 2.16 GB | 0.85 MB (54,741 transitions) |
| `policy_value` | 917 ms | 1.7 ms, 2.2 MB extra memory |
| `value_range` | 12.4 s | 6.4 ms |
| `occupancy` | 312 ms | 2.4 ms |
| 1,000 trajectories | not run | 4.9 ms |

All eight reference values (X and O; random, minimax and best-reply policies, and the
backward-induction optimum) match ttt_research's own evaluator to 2.2e-16.

**Synthetic stress case** (same size, but every pair has 9 random successors: 443,375
transitions, 5.5 MB): `policy_value` 18.6 ms with 17.6 MB extra memory, `value_range` 14.2 ms,
`occupancy` 9.8 ms, 1,000 trajectories 28.2 ms.

Both meet the targets.

**Batched evaluation** (`exact.policy_values`): equal to the loop to 1e-12 on dense and sparse
MDPs (tests/test_batched.py). On dense MDPs it is 2.5 to 8 times faster than a loop (S = 20 to
100, K = 200 to 1,000; the ratio varies between runs). On sparse MDPs a loop is faster
(2.4 ms against 3.6 ms per policy on tic-tac-toe), so `policy_values` loops internally there.

## Correctness of the sparse path
* Every exact routine agrees with the dense implementation to 1e-12 (tests/test_sparse.py).
* With the same seed, the sparse and dense samplers return identical trajectories, and the
  sparse sampler is exact on the last rows of a 30,000-row matrix (tests/test_data.py).
