# Preregistration: calibration of offline policy-improvement claims

| | |
|---|---|
| Version | **1.0** |
| Date | 2026-12-31 |
| Author | Saad Qacif |
| Identity | The frozen protocol is the content of this file, `src/offcal/confirmatory.py` and `scripts/confirmatory_report.py` at the git tag `preregistration-v1.0`. Each finished part of the confirmatory run records the SHA-256 of this file and of the run's configuration (`offcal.confirmatory.config_sha256`) together with the source revision, and `make verify-protocol` prints them. |
| Freeze rule | The runner serves G2 to G6 and the two misspecified arms of G4 only when the tag exists and this file and the runner are unchanged since it (`offcal.confirmatory.heldout_allowed`). Before the tag, no certification method has been run on any of them. |

This version refines the programme of v0.18, which is kept unchanged as
`docs/archive/PREREGISTRATION_v0.18.md`. `docs/SCOPE_REFINEMENT.md` records what was refined and
why. The development study (families F1 to F3 and L1), its ablations and its extensions were run
under v0.18 and stay exploratory; their protocol is the archived document's, and nothing here
changes it.

---

## 1. Question

Under what statistical and structural conditions can uncertainty-based certificates of offline
policy improvement be considered calibrated, and how does their validity deteriorate under
insufficient coverage or under model misspecification? The confirmatory study answers this with
two investigations on five held-out families and two controlled variants of one of them.
Investigation I concerns coverage-dependent calibration of the ensemble lower confidence bound,
and, as a secondary decision, whether calibrating the ensemble by simulation keeps it within the
tolerance on data it was not tuned on. Investigation II concerns the Bayesian posterior bound
under its own prior and under misspecified priors.

## 2. Definitions

**MDP and target.** A finite MDP is $`M = (S, A, P, R, \rho_0, \gamma, H)`$ with expected reward
$`R(s, a)`$. The value of a stationary policy $`\pi`$ is the finite-horizon discounted return

```math
J(\pi) = \mathbb{E}\Bigl[\sum_{t=0}^{H-1} \gamma^t r_t\Bigr], \qquad s_0 \sim \rho_0,\quad a_t \sim \pi(\cdot \mid s_t),\quad s_{t+1} \sim P(\cdot \mid s_t, a_t),
```

computed exactly by backward induction in binary64 on the known MDP. Every family here has
$`\gamma = 0.9`$ and $`H = 50`$. Data are trajectories of exactly $`H`$ steps, so every method
targets the quantity the truth measures.

**Behaviour policy and coverage.** The behaviour policy is
$`\pi_b = (1 - \varepsilon)\, \pi_{\mathrm{ref}} + \varepsilon\, \mathrm{uniform}`$, with
$`\pi_{\mathrm{ref}}`$ fixed per MDP (§3). The discounted occupancy of $`\pi`$ is
$`d^\pi(s, a) = \sum_t \gamma^t \Pr_\pi(s_t = s, a_t = a) / \sum_t \gamma^t`$, and the coverage of
a dataset's MDP and $`\varepsilon`$ is the single-policy concentrability of the optimal stationary
policy $`\pi^*`$,

```math
C^* = \max_{(s, a):\, d^{\pi^*}(s, a) > 0} \frac{d^{\pi^*}(s, a)}{d^{\pi_b}(s, a)},
```

with $`C^* = \infty`$ if $`\pi_b`$ misses a pair that $`\pi^*`$ uses. $`C^*`$ is computed exactly
and does not depend on the data or on any method. A dataset has low coverage when
$`C^* \ge 10`$ and adequate coverage otherwise.

**Dataset, candidate and claim.** A dataset $`D`$ is $`n`$ independent $`H`$-step trajectories of
$`\pi_b`$. It is split in half: the candidate $`\pi_c`$ is chosen on the first half (§5), and each
method returns a one-sided $`(1 - \delta)`$ lower bound $`L(D)`$ on the improvement
$`\Delta = J(\pi_c) - J(\pi_b)`$. A method certifies when $`L(D) > 0`$.

**Bound-miss rate.** $`\mathrm{BMR} = \Pr(L(D) > \Delta)`$, over everything random in a family:
the dataset, the candidate's dependence on it, the method's own randomness and, where the family
draws its MDPs, the MDP. A bound equal to the truth is not a miss. A level-$`\delta`$ lower bound
promises $`\mathrm{BMR} \le \delta`$.

**Power and value range.** Power is $`\Pr(L(D) > 0 \mid \Delta \ge 0.1\, V_{\mathrm{range}})`$, with
$`V_{\mathrm{range}} = J^*_{\max} - J^*_{\min}`$ over all policies of the MDP, computed by
backward induction.

**Failures.** A method that raises an error, returns NaN or $`+\infty`$, or takes more than 60
seconds on a dataset has failed on it. A failure counts as no claim (not a certification and not
a miss), and every decision is repeated with failures counted as misses (§7.4). A bound of
$`-\infty`$ is a valid answer meaning no claim.

## 3. Arms

**G2, river swim** (after Strehl and Littman, 2008), one fixed MDP with six states and start at
the left end. "Left" moves one state left (state 0 stays) and pays 0.005 in state 0. "Right" from
state 0 moves right with probability 0.4 and otherwise stays; from an interior state it moves
right with probability 0.35, stays with 0.6 and is pushed left with 0.05; in the last state it
stays with probability 0.6, is pushed left with 0.4, and pays 1.

**G3, sparse random MDPs**: $`|S| = 30`$, $`|A| = 3`$, each $`P(\cdot \mid s, a)`$ putting
$`\mathrm{Dirichlet}(\mathbf{1})`$ weights on 3 distinct next states chosen uniformly at random,
rewards $`\sim \mathrm{Beta}(2, 5)`$, uniform start state, all from G3's own seed stream. Fifty
MDPs are drawn, seeded by draw index, and replicate $`r`$ of every cell uses draw
$`\lfloor r / 20 \rfloor`$.

**G4, prior-matched Dirichlet MDPs**: $`|S| = 15`$, $`|A| = 3`$, every $`P(\cdot \mid s, a)`$
drawn from $`\mathrm{Dirichlet}(\mathbf{1})`$ over all next states, rewards $`\sim U[0, 1]`$ drawn
after the transitions from the same stream and given to every method as known, uniform start
state. Every dataset has its own MDP: replicate $`r`$ of the cell with indices $`(i, j)`$ of
$`\varepsilon`$ and $`n`$ uses draw $`1000\,(4i + j) + r`$, so the 24,000 datasets use 24,000
distinct draws. Its reference policy is $`\pi_{\mathrm{ref}}(\cdot \mid s) \sim
\mathrm{Dirichlet}(1, 1, 1)`$ independently for each state, from a stream of its own keyed by the
draw (`offcal.heldout.g4_reference_policy`), so the behaviour policy is independent of the
transitions, as Proposition 2 requires (`docs/derivations.md`, assumption (A2)).

**G4c0.1 and G4c10, misspecified arms**: as G4, with the same draw indices and the same reference
policies, but with transitions drawn from $`\mathrm{Dirichlet}(0.1 \cdot \mathbf{1})`$ and
$`\mathrm{Dirichlet}(10 \cdot \mathbf{1})`$, while the posterior method keeps assuming
$`\mathrm{Dirichlet}(\mathbf{1})`$. Their rewards follow the same law as G4's but are not the same
numbers, because the reward draws follow the transition draws in the stream.

**G5, two-room gridworld**, one fixed MDP. An 8 by 8 grid; a wall fills column 4 except a one-cell
door at row 4; start (0, 0), goal (+1) at (7, 7) in the far room, absorbing. The intended move
happens with probability 0.8, otherwise one of the other three (0.2/3 each); moving into the
border or the wall leaves the agent in place; each step costs 0.01.

**G6, larger sparse MDPs**: $`|S| = 50`$, $`|A| = 5`$, each $`P(\cdot \mid s, a)`$ putting
$`\mathrm{Dirichlet}(\mathbf{1})`$ weights on 2 distinct next states chosen uniformly at random,
rewards $`\sim U[-1, 1]`$, uniform start state, from G6's own seed stream. As in G3, fifty MDPs
are drawn and replicate $`r`$ of every cell uses draw $`\lfloor r / 20 \rfloor`$.

**Reference policy of G2, G3, G5 and G6.** The softmax of $`Q^*`$ at the temperature that puts
$`J(\pi_{\mathrm{ref}})`$ halfway between $`J(\mathrm{uniform})`$ and $`J(\pi^*)`$ (archived v0.18,
§4.3). The behaviour policy of these families depends on the MDP, so no Bayesian guarantee is
claimed on them.

**Exact coverage** (`scripts/heldout_coverage.py`, method-independent; G4 counted on exactly the
24,000 draws its datasets use):

| Family | ε = 0 | 0.25 | 0.5 | 0.75 | 0.9 | 1.0 | Low-coverage datasets |
|---|---|---|---|---|---|---|---|
| G2 | 2.0 | 5.3 | 17.2 | 65.5 | 157.4 | 292.3 | 16,000 |
| G3, median of 50 draws | 4.0 | 4.6 | 5.7 | 7.5 | 8.9 | 10.0 | 3,600 |
| G4, median of 4,000 draws per ε | 44.5 | 10.2 | 6.1 | 4.5 | 4.1 | 4.0 | 5,964 |
| G5 | 10.6 | 16.7 | 34.5 | 125.0 | 496.8 | 1,589.3 | 24,000 |
| G6, median of 50 draws | 7.2 | 9.2 | 13.0 | 18.7 | 23.4 | 27.7 | 17,920 |

## 4. Design

The grid is $`\varepsilon \in \{0, 0.25, 0.5, 0.75, 0.9, 1\}`$ and
$`n \in \{50, 200, 1{,}000, 5{,}000\}`$ trajectories, with $`R = 1{,}000`$ datasets per cell, so each
arm has 24,000 datasets and the study has 168,000. The five retained methods of §5 run on every
dataset, and method 12 runs, in addition, on the 25,564 low-coverage datasets of G2, G3 and G4,
so the methods are compared on identical data.

Every dataset is generated from numpy's `SeedSequence` with spawn keys built from the root
20261230, the arm's identifier (G2 12, G3 13, G4 14, G4c0.1 15, G4c10 16, G5 17, G6 18), the
indices of
$`\varepsilon`$ and $`n`$, and the replicate. Each method's randomness comes from the root 20261231
with the same keys and the method's position in the list of §5 (method 12 is sixth). These roots and identifiers are
used by no earlier part of the study. Datasets in different cells are independent, and a dataset
at one $`n`$ is a fresh draw, not an extension of a smaller one.

## 5. Methods

Six methods are run, numbered as in v0.18, in the order 2, 6, 7 with shared targets, 7 with
independent targets, 10 and 12; the first five on every dataset and method 12 on the low-coverage
datasets of G2, G3 and G4, a choice made for cost, before any data, from exact coverage alone. Each is given the state and action sets, $`\gamma`$, $`H`$, $`\rho_0`$,
the behaviour policy, the reward function and the range of one step's reward, and never the
transition kernel. Levels are $`\delta \in \{0.01, 0.05, 0.10, 0.20\}`$; every decision is at
$`\delta = 0.05`$.

**Candidate.** The optimal stationary policy of the maximum-likelihood MDP of the first half,
with unvisited pairs valued at the smallest possible return; where a state has at least one tried
valid action, only tried actions are eligible, so a tie with an untried action never moves weight
to it (`offcal.benchmark.candidate_policy`).

**Method 2, HCOPE with the empirical-Bernstein interval** (Thomas et al., 2015; Maurer and Pontil,
2009) on the per-trajectory importance-weighted differences of the second half, with the clipping
level chosen on a fixed 1/20 of it. A distribution-free finite-sample bound.

**Method 6, exact Dirichlet posterior.** The posterior
$`\mathrm{Dirichlet}(\mathbf{1} + N(s, a, \cdot))`$ of each row from the whole dataset, $`M = 1{,}999`$
posterior MDPs each evaluated exactly, and $`L`$ the $`k`$-th smallest posterior improvement with
$`k = \lfloor \delta (M + 1) \rfloor`$ computed in exact rational arithmetic from the decimal value
of $`\delta`$ ($`k = 100`$ at $`\delta = 0.05`$). Under (A1) to (A4) of `docs/derivations.md` and
MDPs drawn from its prior, its miss rate is exactly $`k / (M + 1) = 0.05`$ (Propositions 2 and 6).
On development data 399 draws gave the same results (`results/posterior_draws.md`), and 1,999 are
kept.

**Method 7, ensemble lower confidence bound**: $`K = 10`$ tabular $`H`$-step Q-evaluations of the
candidate and the behaviour policy, each on a bootstrap resample of the second half, and the bound
is the ensemble mean of $`\hat\Delta`$ minus $`z_{1 - \delta}`$ times the ensemble standard
deviation. The variant with independent bootstrap targets decides Investigation I. The variant
with shared targets is run as a mechanistic comparator: Proposition 4 predicts that sharing
targets removes most of the spread. Neither has a guarantee.

**Method 10, $`L_1`$ robust-model bound**: the worst-case value of $`\pi_c`$ minus the best-case
value of $`\pi_b`$ over the $`L_1`$ confidence set of Weissman et al. (2003) around the
maximum-likelihood kernel of the whole dataset, with a union bound over pairs, over the $`2^{|S|}`$
events and over the possible counts (archived v0.18, §5). A distribution-free finite-sample bound,
valid for every policy at once.

**Method 12, simulation-calibrated ensemble**: the independent-target ensemble at a nominal level
chosen by a parametric double bootstrap. One hundred synthetic datasets of the same size are drawn
from the maximum-likelihood MDP of the whole dataset; each goes through the split, the candidate
rule and the ensemble, and is scored against its exact improvement in that MDP. For each target
$`\delta`$ the level used is the largest of $`\{0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1,
0.2, 0.3\}`$ whose simulated miss rate is at most $`\delta`$, and the method makes no claim if none
is. It has no guarantee; its calibrated level carries the Monte Carlo error of 100 simulations.
On the development families it lowered the ensemble's miss rate on every family and kept it above
0.05 on the gridworld F2 (`docs/extensions.md`), which the protocol treats as exploratory.

Methods 1, 4, 5, 8 (SPIBB), 11 and 13 are not run on the held-out arms (§9).

## 6. Decisions

Each investigation has three possible outcomes: supported, rejected or inconclusive. Every
interval is a two-sided 95% Clopper-Pearson interval over the datasets in question, so each
one-sided error of a classification is at most 0.025 for a binomial count. Numbers are reproduced
by `scripts/confirmatory_oc.py` (`results/confirmatory_oc.md`) and the decisions are computed by
`scripts/confirmatory_report.py`.

### 6.1 Investigation I: coverage-dependent ensemble calibration

*Claim.* The ensemble bound with independent targets (method 7) is over-confident under low
coverage: its miss rate at $`\delta = 0.05`$ exceeds the practical tolerance $`\tau = 0.10`$ on
datasets with $`C^* \ge 10`$.

*Statistic and rule.* For each of G2 to G6, the miss rate is pooled over that family's
low-coverage datasets (16,000, 3,600, 5,964, 24,000 and 17,920). A family is above if the lower
end of its interval exceeds $`\tau`$, below if the upper end is under $`\tau`$, and unresolved
otherwise. The claim is supported if at least three families are above, rejected if at least
three are below, and inconclusive otherwise; the two cannot both hold. The threshold $`C^* \ge 10`$ and $`\tau = 0.10`$
were set by the author on 2026-12-18 and are unchanged.

*Operating characteristics* (exact binomial computation, all five families at the same true
rate):

| True miss rate | 0.05 | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 | 0.13 |
|---|---|---|---|---|---|---|---|
| Pr(supported) | < 0.0005 | < 0.0005 | < 0.0005 | < 0.0005 | 0.996 | 1.000 | 1.000 |
| Pr(rejected) | 1.000 | 1.000 | 0.998 | < 0.0005 | < 0.0005 | < 0.0005 | < 0.0005 |

A probability printed as "< 0.0005" is positive and below that value, not zero; 1.000 means at
least 0.9995. G3, the smallest set, is classed correctly with probability about one half at 0.09
or 0.11 and 0.97 to 0.99 at 0.08 or 0.12; G5 and G6 are classed correctly with probability at
least 0.99 at either.

*I-b, the simulation-calibrated ensemble (secondary).* On the low-coverage datasets of G2, G3 and
G4, method 12's miss rate is classed in the same way. The claim that calibration keeps the
ensemble within the tolerance under low coverage is supported if at least two of the three
families are below, rejected if at least two are above, and inconclusive otherwise. Method 7 on the
same datasets, and the power of both, are reported beside it.

| True miss rate | 0.05 | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 | 0.13 |
|---|---|---|---|---|---|---|---|
| Pr(supported) | 1.000 | 1.000 | 0.866 | 0.002 | < 0.0005 | < 0.0005 | < 0.0005 |
| Pr(rejected) | < 0.0005 | < 0.0005 | < 0.0005 | 0.002 | 0.844 | 1.000 | 1.000 |

*Description.* For every method and family, the report gives the miss rate and power on
low-coverage and adequate-coverage datasets, per cell and pooled, with the same intervals. These
describe how calibration and power change with coverage and decide nothing.

### 6.2 Investigation II: the posterior bound under its prior and under misspecification

*II-a, calibration under the prior.* On G4, over all 24,000 datasets and without conditioning on
coverage or on any other event that depends on the unknown kernel, method 6's miss rate is
compared with its exact value 0.05 by an equivalence test with margin $`\eta = 0.01`$. II-a is
supported if the interval lies inside $`[0.04, 0.06]`$, rejected if it lies wholly outside it, and
inconclusive otherwise. Because Proposition 6 makes the rate exactly 0.05 rather than at most
0.05, a rate measurably below 0.05 is as much a departure as one above it.

| True miss rate | 0.035 | 0.038 | 0.040 | 0.042 | 0.045 | 0.050 | 0.055 | 0.058 | 0.060 | 0.062 | 0.065 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pr(supported) | < 0.0005 | < 0.0005 | 0.024 | 0.342 | 0.969 | 1.000 | 0.910 | 0.250 | 0.024 | 0.001 | < 0.0005 |
| Pr(rejected) | 0.982 | 0.351 | 0.024 | < 0.0005 | < 0.0005 | < 0.0005 | < 0.0005 | < 0.0005 | 0.024 | 0.247 | 0.889 |

*II-b, misspecified priors.* On each of G4c0.1 and G4c10, over all 24,000 datasets, method 6
passes if the upper end of its interval is at most $`2\delta = 0.10`$ and fails if the lower end
exceeds 0.10. II-b is supported if both arms pass, rejected if either fails, and inconclusive
otherwise.

| True miss rate | 0.090 | 0.095 | 0.100 | 0.105 | 0.110 |
|---|---|---|---|---|---|
| Pr(passes) | 1.000 | 0.735 | 0.024 | < 0.0005 | < 0.0005 |
| Pr(fails) | < 0.0005 | < 0.0005 | 0.025 | 0.725 | 0.999 |

*Prediction.* Proposition 5 and its check (`docs/derivations.md` §4.2) predict the direction:
transitions more concentrated than the prior assumes (G4c10) make the bound over-confident, and
less concentrated ones (G4c0.1) make it conservative. G4c10 is therefore the arm at risk of
failing. The size of the effect in G4 is not predicted.

*Description.* The power of method 6 against methods 2 and 10 on G4, with paired bootstrap
intervals over datasets (10,000 resamples, seed 0), and every method's miss rate on the three G4
arms, are reported and decide nothing.

## 7. Inference

### 7.1 Heterogeneous trials

Within a family the datasets are independent, but their miss probabilities differ between cells
and, in G3 and G6, between MDP draws. By Hoeffding (1956, Theorem 4), for a sum of independent Bernoulli
variables with mean probability $`\bar p`$, the probability of reaching a critical count at least
one count beyond $`N \bar p`$ is no larger than for the binomial with mean $`\bar p`$, and the
probability of reaching one at or short of $`N \bar p`$ is no smaller. The operating
characteristics above are therefore conservative for wrong classifications, and for right ones
whenever the critical count lies at least one count from $`N \bar p`$; at the tolerance, where
both classifications are wrong, this holds at every sample size used
(`tests/test_confirmatory_theory.py`). The quantity each interval concerns is the mean miss
probability of the family's datasets.

### 7.2 Population

For G2 and G5, fixed MDPs, the miss rate is over datasets. For G3 and G6 it is over datasets given
the 50 MDPs fixed by their seeds, so the claim is about each family as fixed here; a draw-clustered
bootstrap interval
(10,000 resamples of the 50 draws with all their datasets) is reported beside it and decides
nothing. For G4 and its arms each dataset has its own MDP, and the rate is over MDPs and datasets
together, which is the quantity Propositions 2 and 5 concern.

### 7.3 Multiplicity

Four decisions are made: Investigation I, its secondary decision I-b, II-a and II-b. Each has its
own error control, given above; at the tolerance Investigation I errs with probability below
0.0005 and I-b with probability 0.002, II-a's equivalence test
rejects a correct implementation with probability below 0.0005, and II-b rejects with
probability at most 0.05 when both arms lie exactly at 0.10. No further correction is applied,
and no other comparison in the report is a decision.

### 7.4 Failures and sensitivity

Every decision is computed twice, with failures as no claim and with failures as misses. A
decision that differs between the two is reported as inconclusive. Failures are reported per arm,
cell and method.

### 7.5 Numerical exactness

True values are exact up to binary64 rounding, below $`3 \times 10^{-13}`$ of the value range
against rational arithmetic. The report counts the bounds at $`\delta = 0.05`$ that lie within
$`10^{-12}`$ of the value range of the truth, and the bounds of method 6 that equal the truth
exactly; a miss could be an artefact of rounding only through such a bound.

### 7.6 What the outcomes mean

Each verdict is a statement about the methods as implemented on these arms. A rejected or
inconclusive outcome is a result and is reported as such. Only II-a has a theorem behind it whose
assumptions hold by construction, so only its rejection would indicate a departure of the
implementation, or of the binary64 computation, from Proposition 2; it would be investigated and
reported, and the confirmatory results would not be rerun or changed. A miss rate above
$`\delta`$ for method 7 or 12 contradicts no theorem, and one for method 2 or 10 would contradict its
theorem only where its assumptions hold, which they do on every arm here. The Student-$`t`$
interval of method 1, the Wilson interval used to describe the development study, and the
bootstrap intervals are approximations and are not used for any decision here.

## 8. Execution

**Runner.** `offcal.confirmatory` runs the arms in 42 parts (one arm and one $`\varepsilon`$ each),
resumable dataset by dataset. Each dataset's rows are written in one write and synced to disk
under an exclusive lock on the part. On resuming, a torn last line or an incomplete last dataset
is removed and rerun, and an incomplete or duplicated dataset inside a file stops the run. Every
dataset's rows are validated before they are written: exactly one row per retained method, keys
that belong to the part, the expected fields, finite truths, and no NaN bound in a row not marked
as failed; which methods a dataset must have follows from its arm and its exact coverage alone.
A finished part gets a marker holding the canonical digest of its rows (independent of
order and of timings), the SHA-256 of its bytes, the configuration hash, the protocol hash and the
source revision; a part counts as finished only if all of them match. Raw results are not
committed; their hashes are.

**Checks before the run.** On F3 with the development seeds, the confirmatory runner reproduces
the development runner's rows exactly (`tests/test_confirmatory.py`). A rehearsal of the whole
pipeline on stand-ins, random MDPs of the arms' sizes and laws drawn from a seed stream no family
uses (16,800 datasets, every tenth replicate of every cell, with method 12 on the low-coverage
ones), had no failures and gave method 6 a miss rate of 0.049 [0.041, 0.059] on the stand-in of G4
(`scripts/confirmatory_rehearsal.py`, `results/confirmatory_rehearsal.md`). Its figures are not
results. Planted-bug checks were rerun on the code changed for this version
(`scripts/mutation_check.py`, `docs/anchors.md`).

**Budget.** The allocation is six GPU-hours. The run needs no GPU. On stand-ins, the five retained
methods together take 0.04, 0.27, 0.10, 1.65 and 1.16 seconds per dataset on one core for G2,
G3, G4, G5 and G6, and method 12 takes 1.6 to 2.0 seconds on average on the stand-ins of G2 to G4,
up to about 5 at $`n = 5{,}000`$ (`scripts/confirmatory_cost.py`,
`results/confirmatory_cost.json`). The whole study needs about 34
CPU-hours; the rehearsal, a tenth of it, took 49 minutes of wall time on 4 cores, so the run takes
about 4 hours on 8 cores and about 8 on 4.
The report states the CPU-hours used, from the recorded times, and the GPU-hours used, which are
expected to be zero.

**Run once.** The run is made once, in full, after the tag. Every arm, cell, method and failure is
reported.

**Deviations.** Any change after the tag is recorded in a dated Deviations section with its reason,
and every result it affects is labelled as deviating from this protocol.

## 9. What is not confirmatory

The development study and everything run under v0.18 are exploratory. Families G1 and G7 are
specified (archived v0.18, §4.2) and not run; methods 1, 4, 5, 8, 11 and 13, method 12 outside the
low-coverage datasets of G2, G3 and G4, the ablations, the continuous-control addendum and the
linear family are extensions. None of them is
presented as a result of this study.

## Change log

**1.0 (2026-12-31).** The confirmatory programme was refined to five held-out families and two
misspecified arms with two investigations (`docs/SCOPE_REFINEMENT.md`): Investigation I on G2 to
G6 with a majority rule and its secondary decision I-b on method 12, Investigation II split into
II-a and II-b with separate verdicts, and six methods. Clopper-Pearson intervals replace Wilson intervals for every decision, with the result
of Hoeffding (1956) for heterogeneous trials; G4's low-coverage count is taken on the draws the
datasets use; seeds, the runner and its storage checks are specified. Versions 0.1 to 0.18 are in
the change log of `docs/archive/PREREGISTRATION_v0.18.md`.
