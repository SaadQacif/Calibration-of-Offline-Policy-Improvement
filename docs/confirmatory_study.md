# Confirmatory Study: Results

This document reports the confirmatory study preregistered in `PREREGISTRATION.md` (v1.0, frozen at the tag `preregistration-v1.0` on commit `7bbd999`). Every number below is produced from the raw rows by `scripts/confirmatory_report.py`, whose full output is `results/confirmatory.md`, and every raw file is listed with its digest in `results/MANIFEST.sha256`. The decision rules, families, methods, seeds and grid were fixed before any certification method ran on a held-out family, and nothing in the protocol was changed afterwards.

## Execution

The study ran the five retained methods (HCOPE with the empirical Bernstein bound, the Dirichlet posterior bound with $`M = 1999`$ draws, the ensemble with shared targets, the ensemble with independent targets and the $`L_1`$ robust-model bound) once on each of 168,000 datasets: seven arms (G2, G3, G4, the two misspecified arms G4c0.1 and G4c10, G5 and G6), six behaviour mixtures $`\varepsilon \in \{0, 0.25, 0.5, 0.75, 0.9, 1\}`$, four sample sizes $`n \in \{50, 200, 1000, 5000\}`$ and 1,000 replicates per cell. The simulation-calibrated ensemble (method 12) ran on the 25,564 low-coverage datasets of G2, G3 and G4, as the protocol prescribes. This gives 865,564 method results, none of which recorded a computational failure (an error, a NaN or $`+\infty`$ bound, or more than 60 seconds); this concerns the computation, not the validity of the bounds, which is what the miss rates measure.

The 42 result files were produced on two machines under the same source revision. Each file carries a marker recording the canonical digest of its rows, the configuration digest, the digest of the frozen protocol and the commit the file was computed at. All 42 markers pass the runner's check, and `make verify-confirmatory` (`offcal.provenance`) adds the checks the frozen runner does not make: every recorded commit is a full hash in the repository, descends from the freeze tag and differs from it in none of the 21 files that can change a result (the preregistration, the dependency lock, the two confirmatory scripts and every module the runner imports), and the working tree differs from the tag in none of them either. All 42 parts were computed at the tagged commit itself. Four datasets computed on both machines gave identical values in all 408 fields. The method time summed over all rows is 72.2 CPU-hours; no GPU was used. The 24 bounds that lie within $`10^{-12}`$ of the value range of the truth are all on G5 at $`\varepsilon = 1`$ and $`n = 50`$, where the bound and the true improvement are both exactly zero, so none of them is a miss under the preregistered definition $`L > \Delta`$.

## Decisions

All four decisions are the same whether a failed method result is counted as no claim or as a miss, so the sensitivity rule of the protocol leaves every verdict as stated.

| Decision | Preregistered question | Verdict |
|---|---|---|
| Investigation I | Does the independent-target ensemble miss above 0.10 on low-coverage datasets in at least three of the five families? | rejected |
| Investigation I-b | Does the simulation-calibrated ensemble miss below 0.10 on low-coverage datasets in at least two of G2, G3 and G4? | supported |
| Investigation II-a | Is the posterior bound's miss rate on G4 equivalent to 0.05 within 0.01? | supported |
| Investigation II-b | Does the posterior bound keep its miss rate at most 0.10 under both misspecified priors? | supported |

## Investigation I: Ensemble Calibration under Low Coverage

The independent-target ensemble missed below the tolerance of 0.10 on the low-coverage datasets of every family, with every 95% Clopper-Pearson interval lying entirely below 0.10. Its miss rate was nonetheless above the nominal 0.05 in every family and at both coverage levels, and higher under low coverage than under adequate coverage in each family where both occur.

| Family | Miss rate, low coverage | Datasets | Miss rate, adequate coverage |
|---|---|---|---|
| G2 | 0.0922 [0.0878, 0.0968] | 16,000 | 0.0726 [0.0670, 0.0785] |
| G3 | 0.0781 [0.0695, 0.0873] | 3,600 | 0.0686 [0.0651, 0.0721] |
| G4 | 0.0897 [0.0826, 0.0972] | 5,964 | 0.0781 [0.0742, 0.0821] |
| G5 | 0.0803 [0.0769, 0.0838] | 24,000 | no datasets |
| G6 | 0.0671 [0.0635, 0.0709] | 17,920 | 0.0554 [0.0498, 0.0615] |

For G3 and G6, whose datasets share 50 drawn MDPs, the draw-clustered bootstrap intervals of the low-coverage rate are [0.0688, 0.0870] and [0.0620, 0.0725]; both stay below 0.10. The preregistered hypothesis, that the ensemble's miss rate at $`\delta = 0.05`$ exceeds the practical tolerance $`\tau = 0.10`$ under low coverage, is therefore not supported on these families. The results establish a systematic excess over the nominal miss rate on the evaluated families: the ensemble misses at between 1.3 and 1.8 times the nominal rate under low coverage, and the shared-target ensemble, reported as a secondary method, misses in 36% to 48% of datasets in every family.

## Investigation I-b: Simulation-Based Calibration

On the same low-coverage datasets, the simulation-calibrated ensemble's observed miss rate was below the nominal 0.05 in all three families, roughly half the miss rate of the ensemble it calibrates. The price is a loss of power, defined as the probability of a positive bound when the true improvement is at least a tenth of the value range.

| Family | Method 12, miss rate | Method 7, miss rate | Method 12, power | Method 7, power |
|---|---|---|---|---|
| G2 | 0.0484 [0.0452, 0.0519] | 0.0922 [0.0878, 0.0968] | 0.836 | 0.928 |
| G3 | 0.0436 [0.0372, 0.0508] | 0.0781 [0.0695, 0.0873] | 0.985 | 1.000 |
| G4 | 0.0426 [0.0376, 0.0480] | 0.0897 [0.0826, 0.0972] | 0.924 | 0.998 |

These results support statements of different strength. The observed rate is below 0.05 in all three families, but only on G4 does the whole interval lie below 0.05; on G2 and G3 the intervals include 0.05, so the data do not establish a rate below the nominal level there. In all three families the rate is within the preregistered tolerance of 0.10, which is what Investigation I-b tests. The method carries no finite-sample guarantee: its level is chosen by simulating from the fitted model, so its calibration holds only to the extent that the fitted model resembles the true one, and on these three families it did so closely enough to stay near the nominal level.

## Investigation II: The Posterior Bound under Matched and Misspecified Priors

On G4, whose MDPs are drawn from the posterior's own Dirichlet(1) prior, Propositions 7 and 7a state that the miss rate, averaged over the prior and the data, is exactly $`0.05(1 - q)`$, where $`q`$, the probability that the improvement does not depend on the kernel, is zero in every cell with $`\varepsilon < 1`$; no dataset of the $`\varepsilon = 1`$ cell has a constant improvement, which gives the arm's $`q`$ a 95% upper confidence bound of 0.00015. The statement is about the average over the prior, not about any fixed MDP. The observed rate was 0.0513 [0.0486, 0.0542] over 24,000 datasets, inside the preregistered equivalence margin of $`0.05 \pm 0.01`$. The posterior always assumes $`\mathrm{Dirichlet}(\mathbf{1})`$. When the true transitions were drawn with concentration 10 (G4c10), so that the assumed prior is ten times more diffuse than the truth, the miss rate was 0.0541 [0.0513, 0.0570], and when they were drawn with concentration 0.1 (G4c0.1), so that the assumed prior is ten times more concentrated than the truth, it was 0.0282 [0.0262, 0.0304]; both are below the tolerance of 0.10, and the posterior bound's power was 1.000 to three decimals on all three arms. Compared with the robust-model bound on G4, the posterior bound's power was higher by between 0.360 and 0.372 (descriptive bootstrap interval), and the empirical Bernstein HCOPE bound certified nothing at the 50-step horizon on any arm.

## Other Retained Methods

The HCOPE and robust-model bounds did not miss on any family, in line with their frequentist guarantees, and HCOPE certified in no dataset whose improvement met the power threshold. The robust-model bound's power ranged from 0 on G5 to about 0.70 on the G4 arms. On the two-room gridworld G5, whose datasets are all low coverage, the posterior bound missed at 0.028 with power 0.60, the lowest power of the posterior bound on any family, which shows how far a sparse behaviour policy in a larger state space limits what any of these methods can certify. Cell-by-cell miss rates for every arm and method are in `results/confirmatory.md`.

## Post Hoc Analyses

The analyses in this section were specified after the results above were seen. They are not part of the preregistration, decide nothing, and are reported as post hoc; `scripts/posthoc_analyses.py` produces them from the raw results, in full in `results/posthoc.md`, and `docs/derivations.md` (Sections 1.6, 3.4 and 8) gives the theory they use.

The error probability that the preregistration gives for Investigation I assumes the same true miss rate in every family. Under the composite null, with two families far below the tolerance and three at it, the majority rule errs with probability up to 0.073, and the two-of-three rule of I-b up to 0.049. A Bonferroni partial-conjunction test, valid for any configuration of the families' rates, with per-family p-values that are valid for heterogeneous trials by Hoeffding's theorem, gives $`p = 9.8 \times 10^{-6}`$ for the claim that at least three of the five families lie below 0.10 and $`p = 5.5 \times 10^{-61}`$ for the claim that at least two of the three lie below 0.10 for method 12. Both preregistered verdicts hold under this stronger guarantee.

Decision-level metrics separate overstated improvement from false certification. On G2, G3, G4, G6 and both misspecified arms, the shared candidate improved on the behaviour policy in every one of the 24,000 datasets, so a missed bound there overstates a real gain and no certification is false. On G5, 0.095 of candidates did not improve; the shared-target ensemble certified one of them in 0.0047 of datasets, the independent-target ensemble in 0.0001 and the posterior bound in none. The mean amount by which a missed bound exceeds the true improvement ranged from 0.0024 to 0.0876 of the value range for the independent-target ensemble and from 0.0011 to 0.0879 for the posterior bound.

Across the 50 MDP draws of G3, the ensemble's per-draw miss rate over all coverage levels ranged from 0.048 to 0.098, and across those of G6 from 0.023 to 0.110, with one draw of G6 above 0.10. Paired comparisons on identical datasets, with an exact McNemar test for the sharp null of equal miss probabilities on every dataset and a conservative finite-sample test for the weaker null of equal average miss probabilities, both Holm-adjusted and conditional on the drawn MDPs, find the independent-target ensemble missing less often than the shared-target ensemble and more often than the posterior bound on every arm, and method 12 missing less often than method 7 on each of the three families where it ran. The ensemble's spread, recovered exactly from the bounds recorded at two levels, is never zero outside G5. In G5 it is zero on 7.0% of datasets, all at $`\varepsilon \ge 0.75`$ and nearly all at $`n \le 200`$, where all ten members estimate a zero improvement; these datasets give $`\Pr(S = 0, \text{miss}) = 0.032`$, and method 7 misses on 0.080 of G5's datasets but on 0.051 of those with positive spread, so in G5 its excess is the zero-spread mechanism of Proposition 8. On the other families the excess is of the size that Corollary 4's finite-ensemble term predicts for ten members (0.076 at a nominal 0.05).

## Numerical Verification and Independent Recomputation

Reference values are computed in binary64, and Proposition 10 of `docs/derivations.md` bounds the rounding error of a computed improvement by at most $`1.7 \times 10^{-12}`$ on every held-out family. `scripts/numerical_verification.py` evaluates that bound on every recorded row. Outside G5 no decision lies within it; on G5 eight datasets, whose candidate is the uniform behaviour policy itself, have an improvement of zero, confirmed in rational arithmetic, and none of the 160 finite miss indicators on them, at any level, differs from the exact one. On the 1,668 G5 datasets with zero ensemble spread, every member's estimate is exactly zero for the gridworld as defined (or, for one dataset, equal in rational arithmetic for its binary64 version), and within $`2.4 \times 10^{-15}`$ of zero for the binary64 version, whose step costs differ from $`-0.01`$ by at most $`1.2 \times 10^{-16}`$. No miss changes; the 35 certifications of method 8 on these datasets, 10 of them false, owe their positive sign to that representation and to rounding, not to the data. `scripts/independent_recomputation.py`, which shares no code with the study, recomputes every count, interval, class and verdict of the four investigations and the two partial-conjunction p-values from the raw rows, and all agree with the reported values (`results/independent_recomputation.md`). `results/confirmatory_provenance.md` records, for each result file of the original execution, its rows, canonical and byte digests, configuration, protocol and source revision, with the seed roots and the locked dependency versions. It is written once from the original files and is not regenerated by a reproduction; `make compare-reproduction` compares a new run with it through the canonical digests, which exclude timings, and, given the original files, row by row.

## Reproduction of a Prespecified Subset

One dataset from each of the 42 parts, chosen by a seeded rule written before any of them was recomputed (`scripts/reproduction_subset.py`), is recomputed from its seeds by `tests/test_reproduction_subset.py` on every run of the test suite, including continuous integration on a machine other than the two that produced the results. Every bound and true improvement must agree with the recorded row to $`10^{-9}`$ of the value range, and every miss and certification decision exactly; all 42 agree.

## Scope of the Conclusions

The conclusions apply to the five held-out families and the grid of behaviour mixtures and sample sizes fixed in the protocol, all finite tabular MDPs with 6 to 64 states, 2 to 5 actions, a discount of 0.9, a 50-step horizon and a fixed candidate rule, with between one fixed MDP (G2, G5) and a fresh MDP for every dataset (the G4 arms); the reference policy values are computed by backward induction, exact up to floating-point rounding. Investigation I's verdict rests on a tolerance of 0.10 chosen before the run; at the nominal level of 0.05, the ensemble is miscalibrated on every family, and the study measures the size of that miscalibration rather than only its sign.
