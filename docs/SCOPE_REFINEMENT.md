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

The confirmatory protocol was refined before any held-out method evaluation, to concentrate
statistical power on coverage-dependent miscalibration, Bayesian calibration under matched and
misspecified priors, and the effectiveness of simulation-based recalibration. The refined design
keeps the original sample-size grid and replication depth while allocating computation across
structurally distinct MDP families. The original programme, the exploratory investigations, the
computational profiling and the design decisions remain documented in the version-controlled
record.

The question the confirmatory study answers is: under what statistical and structural conditions
can uncertainty-based certificates of offline policy improvement be considered calibrated, and how
does their validity deteriorate under insufficient coverage or model misspecification? It is
answered by two investigations.

**Investigation I, coverage-dependent ensemble calibration**, asks whether the independent-target
ensemble's bound-miss rate exceeds a practical tolerance of 0.10 on datasets whose exact coverage
is low ($`C^* \ge 10`$), and describes how its miss rate and power change between low and adequate
coverage. It runs on five families with different structure: river swim (G2), whose difficulty is
exploration; sparse random MDPs (G3), which are structurally unlike the posterior's prior;
Dirichlet MDPs (G4), drawn from that prior; a two-room gridworld (G5), whose door is a bottleneck
that uniform behaviour rarely passes; and larger sparse MDPs (G6) with two successors per pair.
Its secondary decision asks whether the simulation-calibrated ensemble (method 12), which on the
development families lowered the ensemble's miss rate, keeps it within the tolerance on the
low-coverage datasets of G2, G3 and G4, which it was never tuned on. The shared-target ensemble is kept as a mechanistic
comparator, because Proposition 4 predicts that sharing targets removes most of the spread; the
empirical-Bernstein bound and the $`L_1`$ robust-model bound are kept as the finite-sample
distribution-free references. The five retained methods run on the same datasets; method 12
runs on the low-coverage subset of those datasets in G2, G3 and G4, so its comparison with the
ensemble is paired on identical data.

**Investigation II, Bayesian calibration and prior misspecification**, keeps G4 as the positive
control in which Proposition 2 makes the posterior bound's miss rate exactly $`20/400`$ or
$`100/2000`$, and keeps both misspecified arms, with true transition concentrations 0.1 and 10
while the method assumes 1, as controlled robustness checks. The matched arm averages over the
joint law of prior and data, as the theorem does, and is never conditioned on a coverage event
that depends on the unknown kernel.

## Retained components and extensions

Five of the seven held-out families of v0.18 are retained: G2, G3 and G4, whose questions the two
investigations need, and G5 and G6, which give Investigation I two further structures with large
low-coverage sets (24,000 and 17,920 datasets). Each runs the full design of the original plan:
every value of $`\varepsilon`$, every sample size and $`R = 1{,}000`$ datasets per cell. G1 and G7
are reserved for a subsequent scalability investigation: their posterior computations alone were
measured at about 125 hours on 4 cores, a cost not required to evaluate the primary confirmatory
hypotheses. They stay specified, with their exact coverage tables. The methods
that do not bear on the two investigations (HCOPE with the Student-$`t`$ interval, the weighted
importance-sampling bootstrap, the model-based bootstrap and SPIBB) are not run on held-out
families; their development results stand as exploratory evidence. Method 12 has a prespecified
evaluation domain, the low-coverage datasets of G2, G3 and G4, which is where its question arises
and which keeps the cost bounded, since a hundred simulations per dataset make it the most
expensive method per dataset. H3, a statement about the power of
concentration bounds, is replaced by the description of power against coverage within
Investigation I, which uses the two distribution-free bounds that remain. The held-out repetition
of the ablations is an extension; their development results are reported in `docs/extensions.md`
as exploratory. The continuous-control addendum (H4) and the linear family L1 remain extensions in
the same sense. None of these is presented as a result of the confirmatory study.

## Statistical design rationale

Three considerations decided the allocation. First, sample allocation was determined by the
operating characteristics and inferential precision of the prespecified decision rules. With Clopper-Pearson intervals, the low-coverage sets of 16,000 (G2),
3,600 (G3), 5,964 (G4), 24,000 (G5) and 17,920 (G6) datasets give half-widths of 0.005, 0.010,
0.008, 0.004 and 0.004 at a miss rate of 0.10. With five families and a majority rule,
Investigation I gives a verdict at the tolerance itself with probability below 0.0005 and decides
correctly with probability at least 0.996 once the true rate is 0.01 away from it in every family;
with three families and two of three, as for method 12, these are 0.002 and 0.84
(`scripts/confirmatory_oc.py`). The matched arm's 24,000 datasets give an equivalence test around
0.05 that a correct implementation passes with probability at least 0.9995. Reducing $`R`$ or the
grid uniformly would have weakened the low-coverage sets most, since they come from a few cells.

Second, the families and the grid were chosen from method-independent quantities only. The
low-coverage counts come from exact $`C^*`$; for G4 they are counted on exactly the 24,000 draws
the datasets use, one per dataset (`scripts/heldout_coverage.py`). The behaviour policy of G4 is
drawn independently of its transitions (v0.18), so that Proposition 2 applies to it. Which
datasets method 12 runs on also follows from exact coverage alone.

Third, the number of posterior draws was examined on development data. Proposition 2 holds for any
number of draws $`M`$; on 14,400 development datasets, 399 draws and 1,999 draws gave the same miss
rates, power within 0.001 and the same certification in at least 98.9% of datasets
(`scripts/posterior_draws_check.py`, `results/posterior_draws.md`). The computational profile of
the refined protocol permits 1,999 draws per dataset, so the study keeps 1,999, which has the
smaller Monte Carlo error and keeps the confirmatory results directly comparable with the
development study.

## Computational feasibility

The available allocation is six GPU-hours, with CPU time recorded separately. Measured on
stand-ins of the families' sizes and laws, drawn from a seed stream no family uses, on one core
each (`scripts/confirmatory_cost.py`, `results/confirmatory_cost.json`), the five retained methods
together take 0.04, 0.27 and 0.10 seconds per dataset for G2, G3 and G4, and 1.65 and 1.16
seconds for G5 and G6; method 12 takes 1.6 to 2.0 seconds per dataset on average, rising with
$`n`$ to about 5 seconds at $`n = 5{,}000`$. The confirmatory workload of 168,000 datasets, with method 12 on 25,564 of them, is
therefore estimated at about 34 CPU-hours, or about 4.3 hours of wall time on 8 cores. The
development study showed that a GPU does not speed up evaluations of this size, so the study uses
none of the GPU allocation; the six GPU-hours remain unused and are reported as such. The recorded
method time of the run itself was 72.2 CPU-hours (`results/confirmatory.md`): the estimate was
measured on one core of the profiling machine, and part of the run was made on a machine whose
workers were slower per dataset.

## Timing of the decisions

The refinement to G2, G3 and G4 was decided on 2026-12-30, after the development study, its
ablations, its extensions and the linear family had been run and seen. On 2026-12-31, following
computational profiling on independently seeded stand-in MDPs, the design was expanded to include
G5, G6 and method 12 on the low-coverage datasets. Both decisions were taken before any certification method had been run on
any held-out family. The development results informed the design and remain exploratory; nothing
observed on development families is presented as confirmatory.
