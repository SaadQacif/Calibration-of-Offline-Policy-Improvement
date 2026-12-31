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
| 1 | HCOPE, Student-t | Thomas, Theocharous and Ghavamzadeh (2015b), *High confidence policy improvement*, ICML, Algorithm 2 | The formula $`\bar X - (\hat\sigma / \sqrt{m})\, t_{1-\delta, m-1}`$. Its 4 by 4 gridworld has a hand-crafted, unpublished initial policy; mountain car and marketing are not specified; curves are given only as plots | Formula (1), scipy's one-sided t interval to 1e-10 (2), rate 0.029 at $`\Delta = 0`$ over 1,500 datasets (3) |
| 2 | HCOPE, empirical Bernstein with clipping | Thomas, Theocharous and Ghavamzadeh (2015), *High-confidence off-policy evaluation*, AAAI, Theorem 1, Remark 3, Eq. 7 | Formulas, the 1/20 split for choosing $`c`$, $`c \ge 1`$. Table 1 uses a mountain car whose reward, policy class and start state are not given; the marketing simulator is proprietary | Theorem 1 and Eq. 7 written out and matched to 1e-12, including the paper's remark that $`c = b`$ gives Maurer and Pontil (1); the bound uses only the 19/20 not used to choose $`c`$ (1); never above $`\delta`$ at $`\Delta = 0`$ (3) |
| 3 | Self-normalised IS bound | Kuzborskij, Vernade, György and Szepesvári (2021), AISTATS, Theorem 1 | The guarantee assumes a one-step (contextual bandit) problem with one-hot 0/1 rewards; the authors call the extension to MDPs future work | **Withdrawn**: no published guarantee covers $`H`$-step MDPs, so the study would be testing an extension of its own invention rather than the published method |
| 4 | Percentile bootstrap of the weighted-IS difference | Efron's percentile bootstrap, as used by Thomas et al. (2015b), $`B = 2{,}000`$ | Formula only | scipy's percentile bootstrap within Monte Carlo error (2), rate 0.051 at $`\Delta = 0`$ (3) |
| 5 | Model-based bootstrap | Hanna, Stone and Niekum (2017), *Bootstrapping with models*, AAMAS | The tabular model rule (an unseen pair moves deterministically to itself) is stated and is the rule used here; its mountain-car discretisation and cliff-world layout are not given | Self-loop rule (1), exact model values (`tests/test_certifiers.py`), rate 0.045 at $`\Delta = 0`$ (3) |
| 6 | Dirichlet posterior bound | `docs/derivations.md`, Propositions 1 and 2 | Its own theorem | Simulation check of Proposition 2 (`tests/test_posterior.py`) (3), rerun end to end at the study's $`M = 1{,}999`$ and $`\delta = 0.05`$ on MDPs drawn from the method's prior: miss rate 0.045 over 3,000 datasets against an exact 0.05 (3) |
| 7 | Ensemble bound | No single published tabular version; ensembles of value estimates with a mean-minus-spread bound are common practice | No published number exists for this construction | Exact model values (1), rate 0.074 at $`\Delta = 0`$ (3); with the same random stream the independent-target version equals the normal approximation of method 5, to 1e-12 (2) |
| 8 | $`\Pi_b`$-SPIBB | Laroche, Trichelair and Tachet des Combes (2019), ICML, Algorithm 1 and Theorem 2 | Public code (MIT licence, read but not run) and a fully specified gridworld | The gridworld rebuilt from its code, with baseline 0.402 and optimal 0.598 against the published 0.4 and 0.6; $`\zeta`$ of Theorem 2 written out (1); both bootstrapping rules checked at a count equal to $`N_\wedge`$ (1); the benchmark of its Section 3.1 rerun (below) |
| 9 | Robust baseline-regret minimisation | Petrik, Ghavamzadeh and Chow (2016), NeurIPS | Exact optimisation is NP-hard; the approximate algorithm is defined for a deterministic baseline, and the study's baselines are stochastic | **Withdrawn** in preregistration v0.9; method 10 takes its place |
| 10 | Robust-model bound | Weissman, Ordentlich, Seroussi, Verdú and Weinberger (2003), the $`L_1`$ deviation inequality; the construction is standard in robust MDPs | No published number exists for this construction | Worst-case step against scipy's linear programme on 200 random cases (2); radius formula written out (1); exact value at radius 0 and a bracket at radius 0.2 on F2 (1); no miss in 300 datasets on F3 with $`H = 6`$ (3) |
| 11 | Uniform robust certificate (exploratory, preregistration §5a) | Method 10's confidence set, which holds for every policy at once | No published number exists for this construction | With radius zero its policy equals the greedy policy for the optimal $`H`$-step Q-function written out independently, on five random MDPs (1); its worst-case step is method 10's, checked against a linear programme (2); on 20 datasets of F3 its bound never exceeded the true improvement of its own policy, and it tightens as $`\delta`$ grows (3) (`tests/test_constructive.py`) |
| 12 | Simulation-calibrated ensemble (exploratory, §5a) | Iterated (double) bootstrap calibration of a level, as in Beran (1987), *Prepivoting to reduce level error of confidence sets*, Biometrika, applied parametrically to method 7 | No published number exists for this construction | The level rule picks the largest qualifying level and makes no claim when none qualifies (1); when the fitted model is close to the truth (400 trajectories of a four-state MDP) the simulated miss rate at 0.05 is 0.085 over 400 synthetic datasets, against 0.0756 from Proposition 4 for ten exact bootstrap members (3) |
| 13 | Bootstrapped linear fitted-Q evaluation (exploratory, §5a) | Hao, Ji, Duan, Lu, Szepesvári and Wang (2021), *Bootstrapping fitted Q-evaluation for off-policy inference*, ICML | The estimator and the trajectory bootstrap; no experiment of the paper uses a finite linear MDP with exact values | Exact on population statistics, where the regression is well specified (1); agrees to $`10^{-9}`$ with ridge regression on the raw transitions by numpy's least squares (2); miss rate 0.080 at 0.05 over 300 datasets of a small linear MDP, so the percentile bootstrap is somewhat optimistic at that size (3) (`tests/test_linear.py`) |

Rates at $`\Delta = 0`$ are from the two-step problem in `tests/test_certifiers.py` at
$`\delta = 0.05`$ with 80 trajectories per dataset.

## The SPIBB gridworld benchmark

Section 3.1 of the SPIBB paper runs $`\Pi_b`$-SPIBB on a 5 by 5 stochastic gridworld with a fixed
baseline, for datasets from 10 episodes upward, and reports the mean and the 1%-CVaR (the mean of
the worst 1% of runs) of the true value of the returned policy over 100,000 datasets per setting
(Figure 1). The figure is a set of curves and heat maps without tabulated values. Its heat maps
colour each setting by the normalised 1%-CVaR $`(\rho - \rho_b) / (\rho^* - \rho_b)`$ on a scale
from −1 (red) through 0 (yellow, the baseline) to 1 (green). The claims that can be checked are
therefore those of its text: the method is safe except "with a low N∧ on 10-trajectory datasets",
it is "more conservative and therefore safe" with $`N_\wedge = 20`$ (Figure 1(f)), and its mean
approaches the optimal value as the data grow. The paper gives no formal definition of safe; its
text reads it off the 1%-CVaR against the baseline.

`scripts/reproduce_spibb.py` reruns the benchmark with this repository's implementation, with
unseen pairs ending the episode in the model as in the public code, 1,000 datasets per setting,
and both bootstrapping rules ($`N(s, a) \le N_\wedge`$ in the code, $`N(s, a) < N_\wedge`$ in the
paper). The baseline's true value is $`\rho_b = 0.4023`$ and the optimal value
$`\rho^* = 0.5977`$.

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

Two of the three claims are reproduced. With $`N_\wedge = 5`$ and 10 episodes, some returned
policies are worse than the baseline and the 1%-CVaR is well under it; from 50 episodes no run in
1,000 falls below it, and the mean rises to about 0.596 at 1,000 episodes. With $`N_\wedge = 20`$
and 10 episodes no pair is trusted, so the method returns the baseline itself.

The third claim is the one setting that needed more work: with $`N_\wedge = 20`$ and 20 episodes,
some policies are worse than the baseline. `scripts/spibb_gap.py` tests the possible causes one at
a time, on 100,000 datasets per setting as in the paper, with a bootstrap 95% interval for the
1%-CVaR. Each variant changes one thing from the rerun: the bootstrapping rule; the model of unseen
pairs (the study's self-loop instead of the code's terminal row); and the policy-iteration loop,
replaced by a transcription of the public code's own loop (argmax every iteration, stop once
$`Q`$ changes by at most $`10^{-9}`$), with equal $`Q`$-values broken towards the first action, as
in the code, or towards the last.

| variant, 20 episodes, $`N_\wedge = 20`$ | below baseline | 1%-CVaR [95% interval] | normalised 1%-CVaR |
|---|---|---|---|
| rerun (paper's rule, unseen pairs terminal) | 0.0166 | 0.3922 [0.3918, 0.3926] | −0.051 |
| code's rule, $`N \le N_\wedge`$ bootstrapped | 0.0125 | 0.3930 [0.3927, 0.3934] | −0.047 |
| unseen pairs self-loop | 0.0040 | 0.3985 [0.3980, 0.3989] | −0.019 |
| code's loop, ties to the first action | 0.0125 | 0.3930 [0.3927, 0.3933] | −0.047 |
| code's loop, ties to the last action | 0.0125 | 0.3930 [0.3927, 0.3934] | −0.047 |

For comparison, the same script at 10 episodes and $`N_\wedge = 5`$, the setting the paper calls
unsafe, gives a normalised 1%-CVaR of −0.242 with the code's rule and loop (5.7% of runs below the
baseline). At 50 episodes and $`N_\wedge = 20`$ fewer than 1 in 10,000 runs fall below
the baseline under every variant, and the normalised 1%-CVaR is between +0.29 and +0.36.

The tie-breaking order has no effect: the code's loop gives the same values with either order, and
the same values as this repository's loop with the code's rule. The bootstrapping rule and the
model of unseen pairs change the size of the shortfall but none removes it. Sample size does not
explain it either: at 100,000 datasets the interval for the 1%-CVaR lies wholly below the baseline.
The 1,000-run table above overstates the shortfall (0.387 against 0.393 at 100,000 datasets),
because a 1%-CVaR over 1,000 runs is the mean of only 10 of them. What remains is a real shortfall
in this setup, of 0.047 on the paper's normalised scale for its own code's rules, against −0.24 in
the setting the paper calls unsafe. On a heat map running from −1 to 1, a cell at −0.05 is
indistinguishable from the yellow of the baseline, so the most likely reading is that the paper's
"safe" for $`N_\wedge = 20`$ is a statement at the resolution of its heat map, not a claim that no
shortfall exists. This could not be confirmed, because the paper tabulates no values and its code
was read but not run. The study's conclusions do not depend on it: the study scores SPIBB through
its own bound $`-\zeta`$, which never certifies at the study's sizes, and through the rate at which
its policy falls below the baseline, which is measured directly.

## Planted-bug check

Preregistration §8a asks for planted-bug (mutation) checks before the freeze. The exact core was
checked on 2026-12-18 (18 planted bugs, 15 caught, the three survivors closed or shown equivalent).
`scripts/mutation_check.py` does the same for the certification code: 23 one-line bugs in the
certifiers, SPIBB, the shared candidate rule and the runner, each planted alone in a copy of the
repository, with the full test suite run against it. Five survived the first runs, and each showed
something no test checked: that the empirical-Bernstein bound uses only the 19/20 of the data not
used to choose its clip level, that a WIS resample whose weights are all zero counts as no claim
rather than as an estimate of zero, that resampled models give unseen pairs a self-loop, that
SPIBB's two bootstrapping rules differ at a count equal to $`N_\wedge`$, and that a bound equal to
the true improvement is not a miss. A test was added for each, and all 23 bugs are now caught.

For the confirmatory protocol (v1.0) the check was extended on 2026-12-30 to the code written or
changed for it, with nine further planted bugs: the candidate allowed to pick an untried action at
a tie, G4's reference policy drawn from the stream of its transitions, held-out arms served
without the freeze tag, G4's draws shared between cells, G3's datasets assigned to other draws than
the coverage table counts, rows with a missing or repeated method accepted, a completion marker
not bound to the configuration, an incomplete dataset inside a part accepted, and a live writer's
lock taken over. The rank bug was rewritten for the exact rational computation of the rank. When
G5, G6 and method 12 were added on 2026-12-31, two more followed: method 12 skipping datasets at
the coverage threshold, and method 12 run on the misspecified arms. All 34 are caught
(`scripts/mutation_check.py`).
