# Data sheet for the calibration suite

This sheet follows the questions of Gebru et al. (2021), "Datasheets for Datasets", adapted to a
suite of generated problems rather than collected data. It covers suite version 1 (`offcal.suite`,
`docs/suite.md`), which has two parts with separate versions: the development suite on F1 to F3
and the held-out suite on the seven arms of the confirmatory study.

## Motivation

The suite exists to measure whether confidence statements made by offline reinforcement-learning
and safe-policy-improvement methods hold. A method that says "this policy improves on the
behaviour policy with confidence $`1 - \delta`$" makes a claim that can only be checked when the
true values of both policies are known. Standard offline benchmarks know them only approximately,
through further simulation or held-out returns, so the error of the check can be as large as the
effect being checked. Every value in this suite is computed deterministically, by backward
induction in a finite MDP, with a rounding error bounded a priori (`docs/derivations.md`,
Proposition 10), so a bound is either above the true improvement or it is not. The suite was built by
Saad Qacif as part of the preregistered study in this repository.

## Composition

An instance of the suite is a cell and a replicate. A cell is a family, a behaviour mix
$`\varepsilon`$ and a number of trajectories $`n`$; a replicate is one dataset drawn in that cell.
There are three families. F1 is 50 random sparse MDPs with 20 states, 4 actions, 3 successors per
pair with $`\mathrm{Dirichlet}(1)`$ weights and rewards uniform on $`[0, 1]`$. F2 is a 6 by 6
gridworld with a goal, three traps and slippery moves. F3 is a ten-state chain whose reward sits
at the far end, a hard exploration problem. All use $`\gamma = 0.9`$ and a horizon of 50 steps,
and the target is the finite-horizon discounted value. The behaviour policy of a cell mixes a
reference policy, halfway in value between uniform and optimal, with uniform actions in proportion
$`\varepsilon`$; this sets the coverage $`C^*`$, which runs from 2 to over 2,600 across the grid
(preregistration §6). There are 72 cells. A dataset is $`n`$ independent trajectories of exactly
50 steps, each step logged with its state, action, reward and logging probability. The exact
quantities that go with each dataset are the true improvement $`\Delta`$ of the shared candidate,
the coverage $`C^*`$ of the cell and $`C(\pi_c)`$ of the candidate, the value range, and whether
the certification half of the data missed a state-action pair the candidate reaches.

The held-out suite has the same grid of six behaviour mixes, four sample sizes and 1,000
replicates per cell, on seven arms (`PREREGISTRATION.md` §3). G2 is river swim with six states.
G3 is 50 sparse random MDPs with 30 states, 3 actions, 3 successors per pair and
$`\mathrm{Beta}(2, 5)`$ rewards, each shared by 20 replicates of a cell. G4 draws a fresh MDP with
15 states and 3 actions for every dataset, with every transition distribution drawn from
$`\mathrm{Dirichlet}(\mathbf{1})`$, the prior of the posterior bound; G4c0.1 and G4c10 use the
same draw indices with concentrations 0.1 and 10. G5 is an 8 by 8 two-room gridworld with a
one-cell door. G6 is 50 sparse MDPs with 50 states, 5 actions, 2 successors per pair and rewards
uniform on $`[-1, 1]`$. This gives 168,000 datasets. Their coverage differs from the development
families': every dataset of G5 has low coverage, against 3,600 of the 24,000 of G3.

Nothing in the suite describes people. There is no personal, sensitive or confidential
information, and nothing that needs consent.

## How it is generated

Every number is produced by code in this repository from fixed seeds. MDP draws are seeded by
family and draw index; datasets by family, the index of $`\varepsilon`$, the index of $`n`$ and
the replicate, through numpy's `SeedSequence`, so datasets in different cells are independent and
every method sees the same datasets. Exact values come from backward induction; the code that
computes them is tested against rational arithmetic, brute-force enumeration and an independent
solver, and its tests include planted-bug checks (`docs/benchmarks.md`, `tests/`). The sampler is
tested with formal goodness-of-fit tests. No data are stored in the repository; they are
regenerated on demand, and `results/MANIFEST.sha256` records canonical digests of the study's raw
results so that a regeneration can be checked.

## Preprocessing

None. Rewards are deterministic in version 1; the reward-noise variant of the preregistration is
an ablation and not part of the suite.

## Uses

The suite is meant for measuring the calibration of lower confidence bounds on policy improvement
in tabular problems, for comparing such methods on identical datasets, and for testing a new
method's implementation against deterministic reference values before it is used elsewhere. It has been used for the
development study of this repository (`docs/development_study.md`), and its held-out part is the
confirmatory study (`docs/confirmatory_study.md`).

It is not suited for ranking methods by how much they improve a policy, because the candidate is
fixed by a shared rule; for claims about function approximation or continuous states, which the
tabular families cannot speak to (the linear family L1 is a first step and is not part of
version 1); or for tuning a method and then reporting its calibration on the same suite, which
would make the reported rate optimistic. A method tuned on the development families should be evaluated on
the held-out suite, once, and a method tuned on the held-out suite has no unseen families left in
this repository: its held-out numbers are then development numbers.

## Distribution

The suite is distributed as code, with the repository, under the Apache License 2.0. There are no data
files to distribute.

## Maintenance

The suite is maintained in this repository. A change to any family, to the behaviour policies or
to the grid changes the fingerprint part of the suite version, and a change to the candidate rule,
the seeds or the metrics raises the protocol part, so results computed on different problems
cannot be mixed by mistake. Errors are corrected by a new version, and old versions remain
reproducible from the git history.
