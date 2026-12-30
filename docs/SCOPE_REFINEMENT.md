# Scope refinement of the confirmatory study

This document records how the confirmatory programme of this repository was refined between
preregistration v0.18 (2026-12-30), which is kept unchanged as
`docs/archive/PREREGISTRATION_v0.18.md`, and the protocol that is frozen as v1.0. Every decision
below was taken before any certification method was run on any held-out family. The development
evidence, which was used to design the study and is exploratory throughout, is unchanged and stays
part of the repository.

## The original programme

Preregistration v0.18 planned a held-out run on seven families. Hypothesis H1, that an ensemble's
lower confidence bound is over-confident under low coverage, was to be decided on all seven
(tic-tac-toe G1, river swim G2, sparse random MDPs G3, prior-matched Dirichlet MDPs G4, a two-room
gridworld G5, large sparse MDPs G6 and a pipe network G7). Hypothesis H2, that the exact Dirichlet
posterior bound is calibrated under its own prior and degrades gracefully under misspecification,
was to be decided on G4 and two misspecified variants of it. Hypothesis H3 concerned the power of
the concentration-inequality bounds. The six ablations and the simulation-calibrated ensemble were
to be repeated once on every held-out family. Measured on stand-ins of the held-out families, this
programme costs about 147 hours on 4 cores, of which tic-tac-toe and the pipe network account for
about 125: their posterior computations take 12 to 15 seconds per dataset, against a fraction of a
second for the other families.

## The refined question

Following the development-phase investigation and computational feasibility analysis, the
confirmatory programme was refined to concentrate on the mechanisms underlying statistical
calibration, coverage-dependent uncertainty, and model misspecification. The resulting design
prioritizes identifiable statistical contrasts, adequate inferential precision, and reproducible
finite-sample evaluation. Broader investigations remain documented as extensions of the research
framework.

The question the confirmatory study answers is: under what statistical and structural conditions
can uncertainty-based certificates of offline policy improvement be considered calibrated, and how
does their validity deteriorate under insufficient coverage or model misspecification? It is
answered by two investigations.

**Investigation I, coverage-dependent ensemble calibration**, asks whether the independent-target
ensemble's bound-miss rate exceeds a practical tolerance of 0.10 on datasets whose exact coverage
is low ($`C^* \ge 10`$), and describes how its miss rate and power change between low and adequate
coverage. It runs on three families with different structure: river swim (G2), whose difficulty is
exploration; sparse random MDPs (G3), which are structurally unlike the posterior's prior; and
Dirichlet MDPs (G4), drawn from that prior. The shared-target ensemble is kept as a mechanistic
comparator, because Proposition 4 predicts that sharing targets removes most of the spread; the
empirical-Bernstein bound and the $`L_1`$ robust-model bound are kept as the finite-sample
distribution-free references. Every method runs on the same datasets.

**Investigation II, Bayesian calibration and prior misspecification**, keeps G4 as the positive
control in which Proposition 2 makes the posterior bound's miss rate exactly $`20/400`$ or
$`100/2000`$, and keeps both misspecified arms, with true transition concentrations 0.1 and 10
while the method assumes 1, as controlled robustness checks. The matched arm averages over the
joint law of prior and data, as the theorem does, and is never conditioned on a coverage event
that depends on the unknown kernel.

## What was retained, and what became an extension

The three retained families are those whose questions the two investigations need, and whose cost
allows the full design of the original plan for them: every value of $`\varepsilon`$, every sample
size and $`R = 1{,}000`$ datasets per cell. G1, G5, G6 and G7 are not run. G1 and G7 alone would
take about 125 hours, which the available budget does not allow. G5 and G6 add further instances
of structure that G2 and G3 already represent for Investigation I, and they are kept, with their
exact coverage tables, as specified families for an extension of the study. The methods that do
not bear on the two investigations (HCOPE with the Student-$`t`$ interval, the weighted
importance-sampling bootstrap, the model-based bootstrap and SPIBB) are not run on held-out
families; their development results stand as exploratory evidence. H3, a statement about the power
of concentration bounds, is replaced by the description of power against coverage within
Investigation I, which uses the two distribution-free bounds that remain. The held-out repetition
of the ablations and of the simulation-calibrated ensemble is an extension; their development
results are reported in `docs/extensions.md` as exploratory. The continuous-control addendum (H4)
and the linear family L1 remain extensions in the same sense. None of these is presented as a
result of the confirmatory study.

## Why the design is what it is

Three considerations decided the allocation. First, each investigation needs a sample large enough
that its decision rule rarely errs. With Clopper-Pearson intervals, the per-family low-coverage
sets of 16,000 (G2), 3,600 (G3) and 5,964 (G4) datasets give half-widths of 0.005, 0.010 and 0.008
at a miss rate of 0.10, and the rule for Investigation I errs with probability at most 0.002 at the
tolerance itself and decides correctly with probability above 0.84 once the true rate is 0.01 away
from it in every family (`scripts/confirmatory_oc.py`). The matched arm's 24,000 datasets give an
equivalence test around 0.05 that a correct implementation passes with probability at least
0.9995.
Reducing $`R`$ or the grid uniformly would have weakened the low-coverage sets most, since they come
from a few cells.

Second, the families and the grid were chosen from method-independent quantities only. The
low-coverage counts come from exact $`C^*`$; for G4 they are counted on exactly the 24,000 draws
the datasets use, one per dataset (`scripts/heldout_coverage.py`). The behaviour policy of G4 is
drawn independently of its transitions (v0.18), so that Proposition 2 applies to it.

Third, the number of posterior draws was examined on development data. Proposition 2 holds for any
number of draws $`M`$; on 14,400 development datasets, 399 draws and 1,999 draws gave the same miss
rates, power within 0.001 and the same certification in at least 98.9% of datasets
(`scripts/posterior_draws_check.py`, `results/posterior_draws.md`). Because the refined study is
cheap enough at 1,999 draws, the study keeps 1,999, which has the smaller Monte Carlo error and
keeps the confirmatory results directly comparable with the development study.

## Computational feasibility

The available allocation is six GPU-hours, with CPU time recorded separately. On stand-ins with
the sizes of G2, G3 and G4, drawn from a seed stream no family uses, every retained method together
takes 0.04, 0.29 and 0.11 seconds per dataset on one core (`scripts/confirmatory_cost.py`,
`results/confirmatory_cost.json`). The confirmatory workload of 120,000 datasets (the three
families and the two misspecified arms) is therefore about four CPU-hours, about an hour of wall
time on 4 cores. The development study showed that a GPU does not speed up evaluations of this
size, so the study uses none of the GPU allocation; the six GPU-hours remain unused and are
reported as such.

## Timing of the decisions

Every decision in this document was taken on 2026-12-30, after the development study, its
ablations, its extensions and the linear family had been run and seen, and before any certification
method had been run on G2, G3 or G4, or on any other held-out family. The development results
informed the design and remain exploratory; nothing observed on development families is presented
as confirmatory.
