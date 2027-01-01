# The linear family L1

This is roadmap step 13: the development study repeated on L1, the linear MDPs with known features
of preregistration §5a, with every Track A method of the main study, bootstrapped linear fitted-Q
evaluation (method 13), SPIBB (method 9) and the uniform robust certificate (method 11). It has the
design of the main study, 24 cells of $`R = 1{,}000`$ datasets, so 24,000 datasets and 264,000
bounds, and like the rest of the development work it is exploratory and decides no hypothesis.
The tables are in `results/l1_tables.md`, written by `scripts/l1_report.py` from the raw files,
whose canonical digests are in `results/MANIFEST.sha256`. All rates are at $`\delta = 0.05`$ with
Wilson 95% intervals unless a level is named.

The first cell was run on the reference machine and the other five in a Kaggle notebook on a T4
GPU, where the batched value evaluation runs on the GPU and every random draw stays on the CPU
(§7.3). For each GPU part, at least eight datasets were rerun on the reference machine without the GPU from
the same seeds; every bound agreed with the recorded one to within $`3 \times 10^{-13}`$ of the
value range, and no certification or miss changed. No method failed on any dataset.

## Scope of the linear family

In L1 a transition is a mixture, $`P(\cdot \mid s, a) = \sum_{k=1}^{6} \phi_k(s, a)\, \mu_k`$, of
six sparse next-state distributions over 60 states, and the reward is linear in the same features.
The features are given to the methods and $`\mu`$ and $`\theta`$ are not. The tabular methods
ignore the features and estimate 240 rows of 60 probabilities; method 13 estimates the six
weights of a linear Q-function at each of the 50 steps, a model that is exactly right for this
family. The exact coverage $`C^*`$ is low, with a median between 4.0 and 8.1 across the six
behaviour mixes, and the shared candidate improves on the behaviour policy in every one of the
24,000 datasets, by 0.39 of the value range on average. A certification is therefore never false,
and the bound-miss rate is again the measure that separates the methods.

## Pooled results

| Method | BMR | certified | cells above 0.05 |
|---|---|---|---|
| HCOPE t | 0.000 [0.000, 0.000] | 0.000 | 0 of 24 |
| HCOPE EB | 0.000 [0.000, 0.000] | 0.000 | 0 of 24 |
| WIS boot | 0.000 [0.000, 0.000] | 0.000 | 0 of 24 |
| Model boot | 0.021 [0.019, 0.023] | 0.999 | 0 of 24 |
| Posterior | 0.112 [0.108, 0.116] | 1.000 | 18 of 24 |
| Ens. indep. | 0.035 [0.033, 0.038] | 0.999 | 7 of 24 |
| Ens. shared | 0.211 [0.206, 0.216] | 1.000 | 18 of 24 |
| Robust model | 0.000 [0.000, 0.000] | 0.078 | 0 of 24 |
| Linear FQE (13) | 0.052 [0.050, 0.055] | 1.000 | 1 of 24 |
| SPIBB | 0.000 [0.000, 0.000] | 0.000 | 0 of 24 |
| Robust uniform (11) | 0.000 [0.000, 0.000] | 0.084 | 0 of 24 |

A cell counts as above 0.05 when the lower end of its Wilson interval is above 0.05.

## Calibration of the feature-based method

Method 13 is the only method whose miss rate follows the nominal level. Pooled over the family its
miss rate is 0.011, 0.052, 0.100 and 0.198 at $`\delta`$ = 0.01, 0.05, 0.1 and 0.2, and at
$`\delta = 0.05`$ it is between 0.049 and 0.058 at every sample size, including $`n = 50`$. It
certifies every dataset, and its bound is the tightest of the methods that certify: when it
certifies, the true improvement exceeds its bound by 0.020 on average, against 0.154 for the model
bootstrap and 0.148 for the independent ensemble, on a median value range of 3.45. The one cell
above 0.05 ($`n = 50`$, $`\varepsilon = 0.9`$, 0.065 with lower bound 0.051) is about what 24 cells
at the nominal level give by chance. At $`n = 1{,}000`$, its miss rate is the same whether or not the
certification half of the data logged every pair the candidate reaches (0.052 and 0.048), because
the linear model carries what it learns about one pair to the others through the features.

This agrees with the theory behind the method: in a linear MDP the regression of each backup on
$`\phi`$ is well specified, so the bootstrap distribution of the estimate is centred on the truth
up to terms that shrink with $`n`$ (Hao et al., 2021). L1 was built so that this holds exactly,
and the result says that the trajectory bootstrap delivers the calibration the theory promises at
these sample sizes. The experiment does not identify calibration behaviour under feature misspecification, that is,
under only approximate feature realizability, which L1 does not test.

## The tabular methods

The methods that reweight trajectories (HCOPE with either interval, the bootstrap of the weighted
importance-sampling estimate) never certify on L1, at any sample size: with 50 steps the
importance weights of a whole trajectory are too spread out for any of their lower bounds to be
positive. SPIBB never certifies either, as on F1 to F3, because its bound is far below zero at
these sample sizes. The robust model and method 11 never miss and certify only at $`n = 5{,}000`$, where
they certify 31% and 34% of datasets.

The model-based methods certify almost every dataset, and their miss rates grow with $`n`$, which
did not happen on F1 to F3 in this form. The model bootstrap stays calibrated pooled (0.021) and in
every cell, but its miss rate rises from 0.000 at $`n = 50`$ to 0.049 at $`n = 5{,}000`$. The
independent ensemble rises from 0.000 to 0.077, and six of its seven cells above 0.05 are at
$`n = 5{,}000`$. The shared ensemble reaches 0.36 at $`n \ge 1{,}000`$.

The posterior method, which was the best calibrated of the model-based methods on F1 to F3 (at
most 0.012 pooled), misses in 11.2% of the L1 datasets and in 18 of its 24 cells, with a miss rate
of 0.001 at $`n = 50`$, 0.085 at $`n = 200`$, 0.203 at $`n = 1{,}000`$ and 0.158 at
$`n = 5{,}000`$.

Whether the certification half of the data logged every pair the candidate reaches depends
strongly on $`n`$: it never does at $`n = 50`$ and always does at $`n = 5{,}000`$. The two groups
are both large only at $`n = 1{,}000`$, and there the datasets that miss support do miss more often
for the model bootstrap (0.086 against 0.018) and the independent ensemble (0.102 against 0.044),
as on F2 and F3. The misses at $`n = 5{,}000`$, where support is always covered, show that this is
not the whole effect: the miss rates there are 0.049, 0.077 and 0.158 for the model bootstrap, the
independent ensemble and the posterior method. The posterior method misses equally often with and
without support at $`n = 1{,}000`$ (0.203 and 0.204), so its misses have another source.

Proposition 1 makes the posterior bound exact only on average over MDPs drawn from its own prior,
independent Dirichlet rows with concentration 1, and an L1 kernel is far from such a draw: its 240
rows are mixtures of the same six sparse distributions. Proposition 5 (`docs/derivations.md` §4)
bounds the extra miss rate by the distance between the assumed and the true posterior of
$`\Delta`$ without saying its sign. To see whether the prior is what drives the misses, method 6
was rerun at $`n = 1{,}000`$ with concentrations 0.1 and 10, on the 1,200 datasets of those cells
that the ablations also use (`scripts/l1_prior_check.py`, `results/l1_prior.md`). This check was
chosen after the results above had been seen and was not preregistered. The miss rate moves with
the prior's strength in one direction: 0.078 [0.064, 0.095] at concentration 0.1, 0.206 [0.184,
0.230] at 1 and 0.287 [0.263, 0.314] at 10. On the same datasets, the weaker prior removes 178
misses and adds 25, and the stronger prior adds 107 and removes 9. A prior that pulls every row
towards the uniform distribution over 60 states therefore makes the posterior too narrow on L1.
This is the opposite of what the check of Proposition 5 found on a three-state MDP, where true
rows sparser than the prior assumed made the bound conservative; that check drew rows
independently from a Dirichlet distribution, and L1's rows are neither independent nor Dirichlet,
so the direction found there does not carry over. The weakest prior still misses above 0.05, so the prior is not the only cause; the rest
was not examined.

## The calibrated ensemble and the uniform certificate on L1

On the 4,800 datasets of L1 that method 12 shares with the study, it lowers the independent
ensemble's miss rate from 0.034 [0.029, 0.039] to 0.028 [0.024, 0.033], with no cell above 0.05
against one for the ensemble, and certifies the same share (0.999). On the machine that ran it, 140
of these datasets went over the 60 s limit of §8; rerun on the reference machine from the same
seeds they took at most 14 s each with the same bounds (`scripts/retime.py`). Counted as no claim,
the recorded time-outs lower its certification rate to 0.970; counted as misses, its miss rate is
0.056.

Method 11 behaves on L1 as on F1: it never misses and certifies slightly more than method 10 under
the shared candidate (8.4% against 7.8%). Unlike on F2 and F3, its robust-greedy policy costs
nothing here: its mean true improvement is 0.40 of the value range against 0.39 for the shared
candidate, and it is never worse than the behaviour policy. In L1 every pair leads to the same few
next states through the mixture, so the pairs the data cover poorly are not the ones that lead to
the reward.

## Contribution of the linear benchmark family

L1 separates two sources of miscalibration that F1 to F3 did not. The model-based methods still
miss more where the data leave pairs unseen, but on L1 they also miss more as the data grow, with
support fully covered, and the method whose model matches the family's structure is calibrated at
every level and every sample size. A benchmark that reports only tabular families would show the
posterior method as the safe choice among model-based certifiers; L1 shows that this depends on
the family.
