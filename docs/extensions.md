# Extensions and ablations on the development families

This document reports the exploratory methods 11 and 12 of preregistration §5a and the ablations
of §6, all on the development families F1, F2 and F3. None of it decides a hypothesis, and no
held-out family was used. Every ablation and every run of method 12 uses $`R = 200`$ datasets per
cell, every fifth replicate of the development study's 1,000, so each is compared with the study
on the same datasets wherever the datasets are the same. The full tables are in
`results/extensions.md` and `results/ablations.md`, written by `scripts/extensions_report.py` and
`scripts/ablations_report.py` from the raw files, whose canonical digests are in
`results/MANIFEST.sha256`. All rates are at $`\delta = 0.05`$ with Wilson 95% intervals.

The parts were run on three machines: the 4-core reference machine of the development study, a
Windows PC with 8 worker processes, and a Kaggle notebook with a T4 GPU; each part's
`.backend` file records where it ran. For every part run elsewhere, at least eight datasets were
rerun on the reference machine from the same seeds, and every bound agreed with the recorded one to
within $`10^{-12}`$ of the value range, with no certification or miss changed.

## Method 11, the uniform robust certificate

Method 11 chooses its own policy, robust-greedy for the $`L_1`$ confidence set of method 10, and
certifies it with method 10's bound on the whole dataset. Because method 10's event bounds every
policy at once, choosing the policy on the same data costs nothing in validity, and indeed it
never missed in any of the 72,000 datasets. On F1 it certifies 62.5% of datasets against 60.8% for
method 10 with the shared candidate and the split, and on F3 20.0% against 12.6% (80% against
50% at $`n = 5{,}000`$). Neither certifies anything on F2.

The gain in certification comes with a cost in the policy itself. On F3 the mean true improvement
of method 11's policy is 0.73, against 2.25 for the shared candidate, and its policy is worse than
the behaviour policy in 8.1% of the F3 datasets and 15.2% of the F2 datasets, where the shared
candidate is worse in 0.0% and 1.0%. A robust-greedy policy avoids the pairs that the data cover
poorly, and on these families those are often the pairs that lead to the reward.

## Method 12, the simulation-calibrated ensemble

Method 12 keeps the independent-target ensemble of method 7 and chooses its nominal level by a
parametric double bootstrap: 100 synthetic datasets drawn from the maximum-likelihood MDP of the
data go through the whole Track A pipeline, and the level is the largest one whose simulated miss
rate is at most $`\delta`$. On the same datasets it lowers the ensemble's pooled miss rate on every
family.

| Family | Ensemble, miss rate | Ensemble, certified | Method 12, miss rate | Method 12, certified | Cells above 0.05, ensemble | Cells above 0.05, method 12 |
|---|---|---|---|---|---|---|
| F1 | 0.083 [0.076, 0.091] | 1.000 | 0.046 [0.040, 0.052] | 0.996 | 13 of 24 | 1 of 24 |
| F2 | 0.123 [0.114, 0.133] | 0.904 | 0.072 [0.065, 0.080] | 0.716 | 16 of 24 | 7 of 24 |
| F3 | 0.110 [0.101, 0.119] | 0.950 | 0.068 [0.061, 0.076] | 0.848 | 13 of 24 | 2 of 24 |

A cell counts as above 0.05 when the lower end of its Wilson interval is above 0.05. On F1 the
calibration brings the miss rate to the nominal level at almost no cost in certification. On F2
and F3 it removes most of the excess but not all of it, and it pays in certification: it makes no
claim in 19.9% of the F2 datasets and 13.0% of the F3 datasets, where no level qualifies.

The preregistration expected the miss rate to come close to $`\delta`$ where the fitted model is
close to the true MDP and to stay above it where the data miss pairs that the candidate reaches.
F1 fits the first half of that expectation, with miss rates between 0.042 and 0.058 at every
$`n`$. F3 does at $`n \ge 200`$ (0.044 to 0.045) but not at $`n = 50`$, where the miss rate is
0.139, and on F3 the misses come entirely from datasets whose certification split covers every pair
the candidate reaches. F2 fits neither half cleanly: among datasets with full support the miss rate
is 0.064, and at $`n = 5{,}000`$ it is 0.079 [0.065, 0.095], so the excess there is not explained by
missing pairs. On F2, the gridworld, the ensemble's error has a second source that the
simulation in the fitted model does not reproduce.

On the linear family L1 (`docs/linear_family.md`), method 12 lowers the ensemble's miss rate from
0.034 [0.029, 0.039] to 0.028 [0.024, 0.033] on the same 4,800 datasets, with no cell above 0.05
against one, and certifies the same share. Of these datasets, 140 went over the 60 s limit of §8 on
the machine that ran them. Each was rerun on the reference machine from the same seeds
(`scripts/retime.py`) in at most 14 s, with the same bounds, so these time-outs are a property of
that machine and not of the method; the tables use the reference timings and also show the
recorded time-outs counted as no claim (certification 0.970) and as misses (miss rate 0.056).

## Ablations

**Data reuse.** Choosing the candidate on the whole dataset and certifying on the same data, with
no split, is the ablation with the largest effect. On F2 the model bootstrap's miss rate rises from
0.096 to 0.406, the independent ensemble's from 0.123 to 0.443 and the shared ensemble's from 0.468
to 0.907; on the same datasets the model bootstrap misses in 1,604 datasets where the split
version does not, and the reverse happens in 114. On F1 the increase is smaller (0.056 to 0.079 for
the model bootstrap) and on F3 there is none (0.086 and 0.078). The posterior method already uses
the whole dataset in the main study, and its miss rate moves only within its interval. Method 10,
whose bound holds for every policy at once, and the empirical-Bernstein bound do not change, while
HCOPE with the $`t`$ interval rises on F2 from 0.026 to 0.038.

**Prior strength.** With $`\alpha_0 = 0.1`$ the posterior method's miss rate rises from 0.012 to
0.048 on F1, from 0.011 to 0.018 on F2 and from 0.000 to 0.002 on F3, and its certification rate
rises on F2 (0.813 to 0.929) and F3 (0.918 to 0.987). On F1 the weaker prior adds 182 misses on the
same datasets and removes 9. With $`\alpha_0 = 10`$ the miss rate is 0.019 on F1 and unchanged on F2
and F3, and certification falls on F2 (0.813 to 0.563) and F3 (0.918 to 0.692). The default
$`\alpha_0 = 1`$ lies between the two in both respects. The pooled miss rate stays at or below 0.05
on every family for every prior; the closest is F1 at $`\alpha_0 = 0.1`$, at 0.048 [0.042, 0.054].

**Discount.** At $`\gamma = 0.8`$ and $`\gamma = 0.95`$, with the behaviour policies and coverage
recomputed for each discount, the datasets differ from the main study's, so the comparison is
between samples. The order of the methods is the same as at $`\gamma = 0.9`$, and most rates move
by less than their intervals. The exceptions are on F2 at $`\gamma = 0.95`$, where the independent
ensemble rises from 0.123 to 0.153, the model bootstrap from 0.096 to 0.122 and HCOPE with the $`t`$
interval from 0.026 to 0.048, and on F1 at $`\gamma = 0.8`$, where the shared ensemble falls from
0.456 to 0.389.

**Reward noise.** Noise with standard deviation 0.1 times the range of one step's reward changes
only the methods that read the logged rewards. HCOPE with the $`t`$ interval certifies less on F2
(0.762 to 0.643) and misses less (0.026 to 0.017); the bootstrap of the weighted importance-sampling
estimate and the empirical-Bernstein bound are unchanged within their intervals.
