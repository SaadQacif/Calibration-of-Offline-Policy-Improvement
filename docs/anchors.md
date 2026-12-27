# Anchor checks: each method against its published source

The preregistration (v0.6 and earlier) asked every method to reproduce a published number before it
enters the study. Reading the sources showed that this cannot be done for the importance-sampling
and bootstrap methods: none of their published experiments is specified fully enough to rerun.
Preregistration v0.7 therefore replaced the rule by three checks, applied to every method. The
first is the formula: the bound the code computes equals the published statement, written out a
second time in the tests independently of the implementation. The second is a reference
implementation: where an independent one exists (scipy), the two agree on the same data, exactly
or within Monte Carlo error. The third is known-truth validity: on a problem whose answer is known
exactly, the method's error rate is what its published guarantee says it should be
(`tests/test_certifiers.py`). A published number is still reproduced wherever a source makes that
possible, which is the case for SPIBB (below). Sources were read on 2026-12-26.

| # | Method | Source | What the source allows | Checks passed |
|---|---|---|---|---|
| 1 | HCOPE, Student-t | Thomas, Theocharous and Ghavamzadeh (2015b), *High confidence policy improvement*, ICML, Algorithm 2 | Formula: X̄ − (σ̂/√m) t₁₋δ,ₘ₋₁. Its 4×4 gridworld has a hand-crafted, unpublished initial policy; mountain car and marketing are not specified; curves are given only as plots | Formula (1), scipy's one-sided t interval to 1e-10 (2), rate 0.029 at Δ = 0 over 1,500 datasets (3) |
| 2 | HCOPE, empirical Bernstein with clipping | Thomas, Theocharous and Ghavamzadeh (2015), *High-confidence off-policy evaluation*, AAAI, Theorem 1, Remark 3, Eq. 7 | Formulas, the 1/20 split for choosing c, c ≥ 1. Table 1 uses a mountain car whose reward, policy class and start state are not given; the marketing simulator is proprietary | Theorem 1 and Eq. 7 written out and matched to 1e-12, including the paper's remark that c = b gives Maurer and Pontil (1); never above δ at Δ = 0 (3) |
| 3 | Self-normalised IS bound | Kuzborskij, Vernade, György and Szepesvári (2021), AISTATS, Theorem 1 | The guarantee assumes a one-step (contextual bandit) problem with one-hot 0/1 rewards; the authors call the extension to MDPs future work | **Withdrawn**: no published guarantee covers H-step MDPs, so the study would be testing an extension of its own invention rather than the published method |
| 4 | Percentile bootstrap of the weighted-IS difference | Efron's percentile bootstrap, as used by Thomas et al. (2015b), B = 2,000 | Formula only | scipy's percentile bootstrap within Monte Carlo error (2), rate 0.051 at Δ = 0 (3) |
| 5 | Model-based bootstrap | Hanna, Stone and Niekum (2017), *Bootstrapping with models*, AAMAS | The tabular model rule (an unseen pair moves deterministically to itself) is stated and is the rule used here; its mountain-car discretisation and cliff-world layout are not given | Self-loop rule (1), exact model values (`tests/test_certifiers.py`), rate 0.045 at Δ = 0 (3) |
| 6 | Dirichlet posterior bound | `docs/derivations.md`, Propositions 1 and 2 | Its own theorem | Simulation check of Proposition 2 (`tests/test_posterior.py`) (3), rerun end to end at the study's M = 1,999 and δ = 0.05 on MDPs drawn from the method's prior: miss rate 0.045 over 3,000 datasets against an exact 0.05 (3) |
| 7 | Ensemble bound | No single published tabular version; ensembles of value estimates with a mean-minus-spread bound are common practice | No published number exists for this construction | Exact model values (1), rate 0.074 at Δ = 0 (3); with the same random stream the independent-target version equals the normal approximation of method 5, to 1e-12 (2) |
| 8 | Π_b-SPIBB | Laroche, Trichelair and Tachet des Combes (2019), ICML, Algorithm 1 and Theorem 2 | Public code (MIT licence, read but not run) and a fully specified gridworld | The gridworld rebuilt from its code, with baseline 0.402 and optimal 0.598 against the published 0.4 and 0.6; ζ of Theorem 2 written out (1); the benchmark of its Section 3.1 rerun (below) |
| 9 | Robust baseline-regret minimisation | Petrik, Ghavamzadeh and Chow (2016), NeurIPS | Exact optimisation is NP-hard; the approximate algorithm is defined for a deterministic baseline, and the study's baselines are stochastic | **Withdrawn** in preregistration v0.9; method 10 takes its place |
| 10 | Robust-model bound | Weissman, Ordentlich, Seroussi, Verdú and Weinberger (2003), the L1 deviation inequality; the construction is standard in robust MDPs | No published number exists for this construction | Worst-case step against scipy's linear programme on 200 random cases (2); radius formula written out (1); exact value at radius 0 and a bracket at radius 0.2 on F2 (1); no miss in 300 datasets on F3 with H = 6 (3) |

Rates at Δ = 0 are from the two-step problem in `tests/test_certifiers.py` at δ = 0.05 with 80
trajectories per dataset.

## The SPIBB gridworld benchmark

Section 3.1 of the SPIBB paper runs Π_b-SPIBB on a 5 × 5 stochastic gridworld with a fixed
baseline, for datasets from 10 episodes upward, and reports the mean and the 1%-CVaR of the true
value of the returned policy over 100,000 datasets per setting (Figure 1). The figure is a set of
curves and heat maps without tabulated values, so the claims that can be checked are those of its
text: the method is safe except "with a low N∧ on 10-trajectory datasets", it is "more
conservative and therefore safe" with N∧ = 20 (Figure 1(f)), and its mean approaches the optimal
value as the data grow. `scripts/reproduce_spibb.py` reruns the benchmark with this repository's
implementation, with unseen pairs ending the episode in the model as in the public code, 1,000
datasets per setting, and both bootstrapping rules (N(s, a) ≤ N∧ in the code, N(s, a) < N∧ in the
paper). The baseline's true value is 0.4023.

| episodes | N∧ | mean, code rule | mean, paper rule | 1%-CVaR, paper rule | share below baseline, paper rule |
|---|---|---|---|---|---|
| 10 | 5 | 0.4669 | 0.4878 | 0.3555 | 0.035 |
| 10 | 20 | 0.4024 | 0.4024 | 0.4023 | 0.000 |
| 20 | 5 | 0.5369 | 0.5478 | 0.4662 | 0.000 |
| 20 | 20 | 0.4105 | 0.4129 | 0.3872 | 0.015 |
| 50 | 5 | 0.5756 | 0.5786 | 0.5563 | 0.000 |
| 50 | 20 | 0.5170 | 0.5201 | 0.4692 | 0.000 |
| 100 | 5 | 0.5853 | 0.5866 | 0.5723 | 0.000 |
| 100 | 20 | 0.5606 | 0.5629 | 0.5339 | 0.000 |
| 200 | 5 | 0.5905 | 0.5910 | 0.5801 | 0.000 |
| 200 | 20 | 0.5813 | 0.5818 | 0.5695 | 0.000 |
| 500 | 5 | 0.5940 | 0.5943 | 0.5851 | 0.000 |
| 500 | 20 | 0.5905 | 0.5908 | 0.5811 | 0.000 |
| 1,000 | 5 | 0.5957 | 0.5958 | 0.5892 | 0.000 |
| 1,000 | 20 | 0.5939 | 0.5940 | 0.5874 | 0.000 |
| 2,000 | 5 | 0.5967 | 0.5968 | 0.5810 | 0.000 |
| 2,000 | 20 | 0.5961 | 0.5961 | 0.5906 | 0.000 |

Two of the three claims are reproduced. With N∧ = 5 and 10 episodes, 3.5% of the returned policies
are worse than the baseline (5.5% with the code's rule) and the 1%-CVaR is 0.36, well under the
baseline's 0.40; from 50 episodes no run in 1,000 falls below it, and the mean rises to about 0.596
at 1,000 episodes, against an optimal 0.598. With N∧ = 20 and 10 episodes no pair is trusted, so
the method returns the baseline itself. The third claim is not fully reproduced: with N∧ = 20 and
20 episodes, 1.5% of the policies are worse than the baseline and the 1%-CVaR is 0.387, below
0.402, where the paper describes N∧ = 20 as safe. The shortfall is small (0.015, under 4% of the
baseline's value) and could be within what a heat map shows as safe, but this was not resolved:
the baseline Q-table, the transition probabilities and the walls are those of the public code, and
the remaining difference may lie in details not read from it, such as the order in which equal-Q
actions are broken, or in the much smaller number of datasets here (1,000 against 100,000). The
study's conclusion does not depend on it, because the study scores SPIBB through its own bound −ζ,
which never certifies at the study's sizes.
