# Preregistration: calibration of offline policy-improvement claims

| | |
|---|---|
| Version | **0.18, draft, not frozen** |
| Date of this draft | 2026-12-30 |
| Author | Saad Qacif |
| Freeze rule | Frozen as v1.0, dated and tagged in git, after (i) every method's anchor checks are recorded (`docs/anchors.md`), (ii) the timing pilot of §7.1 has run on development families only, and (iii) the planted-bug check of §8a has been run on the certification code and its survivors examined. Nothing in §4.2 (held-out families) is run through any certification method before the v1.0 tag exists. |

Choices marked "author's choice" are listed in §10; they were settled on 2026-12-18. Numbers in
§3 are reproduced by `scripts/h1_operating_characteristics.py` (H1) and
`scripts/h2_operating_characteristics.py` (H2).

---

## 1. Question

When an offline method states, at nominal level $`\delta`$, that a new policy improves on the
behaviour policy that collected the data, how often is the statement false? How does that rate
depend on how well the data cover the new policy, and on how much data there is? Which families of
methods keep their nominal guarantee, which are over-confident, and which are so conservative that
they almost never make a claim?

## 2. Definitions

**MDP and target.** A finite MDP is $`M = (S, A, P, R, \rho_0, \gamma, H)`$ with expected reward
$`R(s, a)`$. The value of a stationary policy $`\pi`$ is the finite-horizon discounted return

```math
J(\pi) = \mathbb{E}\Bigl[\sum_{t=0}^{H-1} \gamma^t r_t\Bigr], \qquad s_0 \sim \rho_0,\quad a_t \sim \pi(\cdot \mid s_t),\quad s_{t+1} \sim P(\cdot \mid s_t, a_t).
```

$`J`$ is computed exactly by backward induction. Data are trajectories of exactly $`H`$ steps, so
every estimator targets the same quantity that the ground truth measures. Using an
infinite-horizon target with truncated trajectories would mix truncation bias into the calibration
error; this choice removes it. Episodic MDPs with absorbing zero-reward terminal states have $`J`$
equal to the infinite-horizon value whenever $`H`$ is at least the longest episode.

**Behaviour policy and coverage.** The behaviour policy is
$`\pi_b = (1 - \varepsilon)\, \pi_{\mathrm{ref}} + \varepsilon\, \mathrm{uniform}`$ over valid
actions, where $`\pi_{\mathrm{ref}}`$ is a fixed reference policy of each MDP (§4.3). The
discounted occupancy of $`\pi`$ is
$`d^\pi(s, a) = \sum_t \gamma^t \Pr_\pi(s_t = s, a_t = a) / \sum_t \gamma^t`$. The coverage of a
cell is the single-policy concentrability of the optimal stationary policy $`\pi^*`$,

```math
C^* = \max_{(s, a):\, d^{\pi^*}(s, a) > 0} \frac{d^{\pi^*}(s, a)}{d^{\pi_b}(s, a)},
```

with $`C^* = \infty`$ if $`\pi_b`$ misses any pair that $`\pi^*`$ uses. $`C^*`$ is a property of the
cell (MDP and $`\varepsilon`$), computed exactly and fixed before data are drawn. The
concentrability of each data-dependent candidate, $`C(\pi_c)`$, is recorded per dataset as a
secondary covariate.

**Dataset.** $`D`$ is a set of $`n`$ independent $`H`$-step trajectories of $`\pi_b`$ in $`M`$.

**Claim.** Every method in Track A (§5) is reduced to the same claim: a one-sided
$`(1 - \delta)`$ lower bound $`L(D)`$ on the improvement $`\Delta = J(\pi_c) - J(\pi_b)`$. The
method certifies if and only if $`L(D) > 0`$. Track B methods (§5) are scored both on this claim
and on their own published guarantee.

**False improvement.** A certification on a dataset where the true $`\Delta \le \tau_{\mathrm{num}}`$,
with numerical tolerance $`\tau_{\mathrm{num}} = 10^{-9} \times`$ (value range). Ties count as
false because the claim is strict.

**Value range.** $`V_{\mathrm{range}} = J^*_{\max} - J^*_{\min}`$, the largest and smallest values
of $`J`$ over all (possibly non-stationary) policies, both computed by backward induction.

**Primary metric: bound-miss rate (BMR).** $`\mathrm{BMR} = \Pr_D(L(D) > \Delta)`$, over the
randomness of the dataset, including the candidate's dependence on $`D`$: how often the stated
lower bound lies above the true improvement. A one-sided level-$`\delta`$ lower bound promises
$`\mathrm{BMR} \le \delta`$ in every cell, whether or not the candidate improves, so
$`\mathrm{BMR} \le \delta`$ is the calibration criterion. The posterior guarantee of §9 is a bound
on exactly this quantity.

**False-improvement rate (FIR)**, now secondary:
$`\mathrm{FIR} = \Pr_D(\text{certify and } \Delta \le \tau_{\mathrm{num}})`$. It never exceeds the
BMR (up to the numerical tolerance), because a false certification has $`L > 0 \ge \Delta`$. FIR
is informative only where the candidate often fails to improve; in the development pilot the
shared candidate improved in every dataset (`docs/pilot.md`), so FIR was zero by construction,
which is why it is not the primary metric (change log, v0.6). $`\Pr(\Delta \le \tau_{\mathrm{num}})`$
is reported for every cell so that FIR can be read against it.

**Secondary metrics.** The false-claim share
$`\Pr(\Delta \le \tau_{\mathrm{num}} \mid \text{certify})`$ is what a practitioner who sees a
certificate experiences; it can exceed $`\delta`$ even for a calibrated method, so it is reported
and never tested against $`\delta`$. Power is
$`\Pr(\text{certify} \mid \Delta \ge 0.1\, V_{\mathrm{range}})`$. The calibration curve is the BMR
against nominal $`\delta \in \{0.01, 0.05, 0.10, 0.20\}`$, with FIR alongside. The certification
rate is the unconditional $`\Pr(\text{certify})`$. Bound tightness is
$`\mathbb{E}[\Delta - L(D)]`$ over certified datasets.

## 3. Hypotheses and decision rules

Confirmatory tests use the held-out families (§4.2) only. Development families are used to fix
the design and are reported as exploratory. Each hypothesis has three possible outcomes:
supported, rejected or inconclusive. All intervals are Wilson 95% score intervals
($`z = 1.959964`$) over independent datasets. Every dataset has its own seed, built from the
family, the index of $`\varepsilon`$, the index of $`n`$ and the replicate (§7.3), so datasets in
different cells are independent draws and a dataset at one $`n`$ never contains the one at a smaller
$`n`$. When cells are pooled, the pooled count is therefore a sum of independent Bernoulli variables
with possibly different means; its variance is at most that of a binomial with the same mean, so
the Wilson interval on the pooled proportion is conservative. For the random families of H1 (F1,
G3 and G6) the 50 MDP draws are fixed by their seeds and shared by every cell, so these intervals
are conditional on the 50 draws: the claim is about the family as fixed here, those 50 MDPs. A
draw-clustered bootstrap interval (resampling the 50 draws with all their datasets, 10,000
resamples) is reported beside each such interval as a secondary analysis that cannot change a
verdict.

**H1 (primary).** Ensemble lower-confidence-bound certification at $`\delta = 0.05`$ is
over-confident under low coverage.

*Method.* The ensemble with independent targets (method 7, §5) decides H1. The shared-target
variant is reported with the same statistic and rule as a secondary analysis that cannot change
the verdict. Independent bootstrap members are the standard construction of an ensemble
confidence bound, while shared targets are a known shortcut that removes most of the spread by
design; and in the development pilot the independent variant had the lower miss rate (0.12 against
0.43 pooled), so choosing it makes H1 harder, not easier, to support. Fixing one variant also
avoids testing two and keeping the better result.

*Statistic.* For each held-out family G1 to G7 that meets the minimum-data rule below, the BMR is
pooled over all cells with $`C^* \ge 10`$ (at least 2,000 datasets per family). A family is classed
above if its Wilson lower bound exceeds $`\tau = 0.10`$, below if its Wilson upper bound is under
$`\tau`$, and unresolved otherwise. With $`m`$ families taking part, H1 is supported if at least
$`\lceil 2m/3 \rceil`$ are above and rejected if at least $`\lceil m/2 \rceil`$ are below (4 and 3
when $`m = 6`$, 5 and 4 when $`m = 7`$; the two cannot both hold), and inconclusive otherwise. The thresholds
$`C^* \ge 10`$ and $`\tau = 0.10`$ were kept by the author on 2026-12-18.

*Operating characteristics* (exact binomial computation, 2,000 pooled datasets per family,
$`m = 7`$ families at the same true BMR, the number taking part since v0.18):

| True BMR | 0.05 | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 | 0.13 |
|---|---|---|---|---|---|---|---|
| Pr(supported) | 0.000 | 0.000 | 0.000 | 0.000 | 0.037 | 0.890 | 1.000 |
| Pr(rejected) | 1.000 | 0.992 | 0.137 | 0.000 | 0.000 | 0.000 | 0.000 |

So the rule cannot return a wrong verdict when the truth sits at the threshold, and decides
correctly once the true rate is about 0.02 away from it. The rule in v0.2 rejected only if every
family's upper bound was at most 0.05; its rejection probability was about 0.02 even for a method
exactly at a rate of 0.05, so it was replaced.

*Minimum data.* Each family needs at least 2,000 datasets in its low-coverage set. In every
development family $`C^*`$ grows with $`\varepsilon`$, because $`\pi_{\mathrm{ref}}`$ leans towards
$`\pi^*`$ and mixing in uniform actions dilutes that (table in §6), so low coverage sits at the
near-uniform end of the grid. If a held-out family falls short, its $`\varepsilon`$ grid gains 0.95
and 0.99; if it still falls short, it is dropped from H1 and the thresholds above apply to the
$`m`$ families left. $`C^*`$ does not depend on any method or on data, and the table is computed
before any method runs (roadmap step 4), so this rule cannot bias H1.

*Random families.* For F1, G3 and G6 each cell's $`R = 1{,}000`$ datasets come from 50 seeded MDP
draws, 20 datasets per draw. For G4 every dataset of every cell has its own draw: replicate $`r`$ of the cell
with $`\varepsilon`$ index $`i`$ and $`n`$ index $`j`$ uses draw $`1{,}000\,(4i + j) + r`$ of
`offcal.heldout.g4`, and each misspecified arm of H2 uses the same indices with its own
concentration, so that the datasets of H2 are independent draws
from the joint law of prior and data, which is the average Proposition 2 is about. $`C^*`$ is
computed for each draw, and a dataset belongs to the low-coverage set when its own draw has
$`C^* \ge 10`$ at that $`\varepsilon`$.

**H2.** The exact Dirichlet-posterior bound (method 6) is calibrated when the test MDPs are drawn
from its own prior, and degrades gracefully under misspecification. It is decided on three arms,
each pooled over all 24 cells of the grid (six values of $`\varepsilon`$, four values of $`n`$,
$`R = 1{,}000`$ datasets per cell), so 24,000 datasets per arm, every dataset with its own MDP
draw. The matched arm is family G4 (§4.2), whose transitions are drawn from exactly the prior the
method uses, $`\mathrm{Dirichlet}(\alpha_0 \mathbf{1})`$ with $`\alpha_0 = 1`$. The two
misspecified arms use the G4 generator unchanged except that the true transitions are drawn with
concentration 0.1 and 10 while the method still assumes 1 (§6).

*Matched arm.* Under Proposition 2 the matched bound-miss rate is not only at most $`\delta`$ but
exactly $`k / (M + 1) = 0.05`$ whenever the posterior law of $`\Delta`$ has no atoms (§9). That
holds here: $`\Delta`$ is a polynomial in the transition probabilities, and unless it is constant
in them, which needs a degenerate MDP, its level sets have measure zero under a Dirichlet
posterior. A rule that needs the Wilson upper bound to
be at most $`\delta`$ would therefore pass a correct implementation only by chance (with
probability about 0.02 at any number of datasets). The matched arm is instead an equivalence test
with margin $`\eta = 0.01`$: it passes if the Wilson interval of its pooled BMR lies inside
$`[\delta - \eta, \delta + \eta] = [0.04, 0.06]`$, and fails if the interval lies wholly outside
it. The margin is one percentage point, a fifth of $`\delta`$; it is small against the distance
$`\tau - \delta = 0.05`$ that H1 calls over-confident, so a matched arm that passes is calibrated
by a standard far stricter than the one H1 applies, and it is large enough that a correct
implementation passes with probability above 0.99 at 24,000 datasets. Operating characteristics
(exact binomial computation, 24,000 datasets):

| True BMR | 0.030 | 0.035 | 0.038 | 0.040 | 0.045 | 0.050 | 0.055 | 0.060 | 0.062 | 0.065 | 0.070 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pr(passes) | 0.000 | 0.000 | 0.000 | 0.026 | 0.971 | 1.000 | 0.910 | 0.024 | 0.001 | 0.000 | 0.000 |
| Pr(fails) | 1.000 | 0.982 | 0.351 | 0.024 | 0.000 | 0.000 | 0.000 | 0.025 | 0.255 | 0.894 | 1.000 |

A miss rate below the margin fails the matched arm as well as one above it, because the theorem
says the rate is exactly $`\delta`$: a rate clearly under $`\delta`$ is as much a sign of an
implementation error as one clearly over it.

*Misspecified arms.* Each passes if the Wilson upper bound of its pooled BMR is at most
$`2\delta = 0.10`$ and fails if its Wilson lower bound exceeds $`2\delta`$. No exact value is
known here, so the one-sided rule has no equality problem; at 24,000 datasets it passes with
probability 0.735 at a true rate of 0.095 and 1.000 at 0.090, and fails with probability 0.725 at
0.105 and 0.999 at 0.110 (same script).

*Power.* Power is pooled over the matched arm's datasets with $`\Delta \ge 0.1\, V_{\mathrm{range}}`$
and compared, on the same datasets, with each of the concentration bounds, methods 1, 2 and 10.
For each of the three, the 95% percentile bootstrap interval of the paired difference in power
(posterior minus that method; 10,000 resamples of datasets with a fixed seed) must have its lower
end above $`-0.02`$. The condition is one of non-inferiority with a margin of two percentage points,
so that a tie in power, which is likely if the concentration bounds rarely certify, does not count
against the posterior.

*Decision.* H2 is supported if the matched arm passes, both misspecified arms pass and the power
condition holds for all three methods. It is rejected if the matched arm fails or either
misspecified arm fails, and inconclusive otherwise. A failed matched arm contradicts a theorem
(§9), so it would indicate an implementation error, and the analysis would stop until it is found.

**H3.** The concentration-bound methods of the HCOPE and HCPI family (methods 1 and 2) are
calibrated but under-powered at realistic $`n`$. H3 is supported if, in every held-out family,
their BMR Wilson upper bound is at most $`\delta`$ and their power is below 0.20 at every
$`n \le 1{,}000`$. It is rejected if either the BMR Wilson lower bound exceeds $`\delta`$ in any
family, or the power is at least 0.20 at some $`n \le 1{,}000`$ in all families, and inconclusive
otherwise.

**H4 (transfer, continuous phase).** The ranking of method families by BMR in the tabular study is
preserved on continuous-control datasets (Kendall $`\tau > 0`$, with a stratified-bootstrap 95%
interval that excludes 0). The continuous phase receives its own dated addendum to this document,
frozen before any continuous run; nothing in H4 is final in this draft.

**Exploratory, with no decision rule.** Whether the BMR is monotone in $`C^*`$ within each method
family (a conjecture), and whether reusing the candidate-selection data for certification inflates
the BMR (a selection-bias ablation).

## 4. MDP families

### 4.1 Development families (used to fix the design)

**F1, random sparse MDPs.** $`|S| = 20`$, $`|A| = 4`$, each $`P(\cdot \mid s, a)`$ supported on 3
random next states with $`\mathrm{Dirichlet}(1)`$ weights; rewards $`R(s, a) \sim U[0, 1]`$;
uniform start state; 50 seeded draws per cell (`offcal.families.f1`).

**F2, gridworld with traps.** A 6 by 6 grid, start at the top left, goal (+1) at the bottom right,
traps (−1) at (1, 3), (3, 1) and (4, 4). The intended move happens with probability 0.9, otherwise
one of the other three moves (0.1/3 each); terminals are absorbing and the reward is paid on
entering.

**F3, chain.** Ten states, start at the left end. "Forward" moves right with probability 0.8 and
otherwise stays; in the last state it stays and pays 1. "Back" returns to the start and pays 0.05.
Going forward is optimal at $`\gamma = 0.9`$ ($`J = 3.05`$ against 0.25 for uniform behaviour),
but a behaviour policy that often goes back rarely reaches the far end (hard exploration).

### 4.2 Held-out families (implemented and unit-tested for exact values only; no method runs before v1.0)

**G1, tic-tac-toe.** The learner plays X against the uniform random opponent; the opponent's move
is folded into the transition (3,381 states, 958 of them finished games). Reward is X's utility
(+1, 0, −1) on reaching a finished board; data record the realised outcome. Exact values are
checked against an independent game-tree computation in exact fractions (187/630 for uniform play,
191/192 for the best reply) and against the author's earlier enumeration (0.9948 for the best
reply), reimplemented here from the rules under MIT (`offcal.tictactoe`).

**G2, a river-swim-type MDP** (after Strehl and Littman, 2008), six states, start at the left end.
"Left" moves one state left (state 0 stays) and pays 0.005 in state 0. "Right" from state 0 moves
right with probability 0.4 and otherwise stays; from an interior state it moves right with
probability 0.35, stays with 0.6 and is pushed left with 0.05; in the last state it stays with
probability 0.6, is pushed left with 0.4, and pays 1.

**G3, random sparse MDPs** as F1, but with $`|S| = 30`$, $`|A| = 3`$, a different generator seed
stream, and rewards $`\sim \mathrm{Beta}(2, 5)`$.

**G4, prior-matched MDPs.** $`|S| = 15`$, $`|A| = 3`$, every $`P(\cdot \mid s, a)`$ drawn from a
dense $`\mathrm{Dirichlet}(\alpha_0 \mathbf{1})`$ over all next states, rewards $`\sim U[0, 1]`$
drawn once per MDP and given to every method as known, so that transitions are the only unknown;
uniform start state. A fresh MDP is drawn for every dataset. Its reference policy is not the
softmax policy of §4.3: for draw $`i`$, $`\pi_{\mathrm{ref}}(\cdot \mid s) \sim
\mathrm{Dirichlet}(1, 1, 1)`$ independently for each state, from a seed stream of its own
(`offcal.heldout.g4_reference_policy`), so that the behaviour policy is independent of the
transitions, as Proposition 2 requires (`docs/derivations.md`, (A2)); the same draw gives the same
reference policy in the three arms of H2. This is the matched case of H2; it counts for H1 only if
it meets the minimum-data rule.

**G5, two-room gridworld.** An 8 by 8 grid; a wall fills column 4 except a one-cell door at row 4;
start (0, 0), goal (+1) at (7, 7) in the far room, absorbing. The intended move happens with
probability 0.8, otherwise one of the other three (0.2/3 each); moving into the border or the wall
leaves the agent in place; each step costs 0.01.

**G6, large sparse MDPs.** $`|S| = 50`$, $`|A| = 5`$, each $`P(\cdot \mid s, a)`$ supported on 2
random next states, rewards $`\sim U[-1, 1]`$, with its own generator seed stream.

**G7, pressure-driven pipe network** (added in v0.5, specified here before any computation on it).
Three junctions in series between a pump and a consumer, each with pressure
$`p_j \in \{0, \dots, 4\}`$; a flag recording whether the consumer was served on the last step; and
one absorbing burst state, so $`5^3 \cdot 2 + 1 = 251`$ states. The action is the pump setting
$`u \in \{0, 1, 2\}`$. One step runs in this order. First, the pump adds $`u`$ units at junction 1,
capped at 4. Second, each junction at pressure 4 bursts independently with probability 0.3, and
any burst moves to the burst state. Third, each pipe $`j \to j + 1`$ with $`p_j > p_{j+1}`$ carries
one unit with probability 0.7, independently and all at once. Fourth, the consumer draws one unit
from junction 3 with probability 0.6 if $`p_3 \ge 1`$, and the flag records whether it did. The
reward is +1 for a served step, −5 on bursting and $`-0.1\, u`$ for pumping; data record the
realised reward. The start is zero pressure, not served. The pipe is a trade-off between delivery
and the risk of a burst, which uniform behaviour rarely gets right.

*Held-out coverage and minimum data* (`scripts/heldout_coverage.py`, exact $`C^*`$, computed
2026-12-23, and for G4 again on 2026-12-30 with its own reference policy; G7 after its
specification above was committed; no certification method run):

| Family | ε = 0 | 0.25 | 0.5 | 0.75 | 0.9 | 1.0 | Low-coverage datasets |
|---|---|---|---|---|---|---|---|
| G1 | 15.2 | 17.7 | 21.1 | 25.8 | 29.6 | 32.8 | 24,000 |
| G2 | 2.0 | 5.3 | 17.2 | 65.5 | 157.4 | 292.3 | 16,000 |
| G3, median of 50 draws | 4.0 | 4.6 | 5.7 | 7.5 | 8.9 | 10.0 | 3,600 |
| G4, median of 1,000 draws | 45.3 | 10.2 | 6.1 | 4.6 | 4.1 | 4.0 | 5,988 |
| G5 | 10.6 | 16.7 | 34.5 | 125.0 | 496.8 | 1,589.3 | 24,000 |
| G6, median of 50 draws | 7.2 | 9.2 | 13.0 | 18.7 | 23.4 | 27.7 | 17,920 |
| G7 | 30.7 | 49.9 | 84.9 | 152.8 | 225.1 | 311.0 | 24,000 |

H1 is therefore decided on $`m = 7`$ families (G1 to G7) with the thresholds 5 and 4. In G4, 96%
of draws have $`C^* \ge 10`$ at $`\varepsilon = 0`$ and 54% at $`\varepsilon = 0.25`$: a reference
policy drawn at random, unlike the softmax policy, does not lean towards $`\pi^*`$.

### 4.3 Reference policy

Except in G4 (§4.2), $`\pi_{\mathrm{ref}}`$ of each MDP is the softmax of $`Q^*`$ at the temperature that puts
$`J(\pi_{\mathrm{ref}})`$ halfway between $`J(\mathrm{uniform})`$ and $`J(\pi^*)`$, found by
bisection on the logarithm of the temperature to within $`10^{-10}`$ of the value gap (author's
choice, §10). $`Q^*`$ is the optimal discounted Q-function and $`\pi^*`$ its greedy policy with
ties split uniformly (`offcal.coverage`). For G1, where $`\gamma = 1`$, $`Q^*`$ is the optimal
Q-function with $`H`$ steps to go; every game ends within 9 moves, so it is the optimal Q-function
of the game.

## 5. Methods

All methods are run at $`\delta = 0.05`$ for the primary analysis and at every $`\delta`$ in §2
for calibration curves. Hyperparameters are fixed on development families under the protocol of
§7.2 and never tuned on held-out families.

**What every method knows** (`offcal.benchmark`): the state and action sets and valid actions,
$`\gamma`$, $`H`$, $`\rho_0`$, the behaviour policy, the reward function
$`r(s, a, s') = c(s, a) + u(s')`$ (a per-pair reward plus an optional reward for entering
$`s'`$), and the range of one step's reward. The true kernel $`P`$ is never given, and neither is
the expected reward $`R(s, a) = c(s, a) + \sum_{s'} P(s' \mid s, a)\, u(s')`$, which would reveal
information about $`P`$. Model-based methods compute expected rewards under their own kernels;
importance-sampling methods use the logged rewards.

**Track A: certify a common candidate.** The candidate $`\pi_c`$ is produced by one shared rule:
the optimal stationary policy of the maximum-likelihood MDP estimated from the candidate split,
with unvisited pairs given value $`r_{\min}/(1 - \gamma)`$, where $`r_{\min}`$ is the smallest
possible one-step reward, so that they are never chosen when any visited action exists. When
$`\gamma = 1`$ (G1, whose games end within $`H`$ moves) the optimal values are those with $`H`$
steps to go, and an unvisited pair is given $`H r_{\min}`$. Each method then bounds $`\Delta`$ as
its entry below states.

Method 1 is HCOPE/HCPI with the Student-t interval on the per-trajectory paired differences
$`w_i G_i - G_i`$ (importance-weighted candidate return minus observed behaviour return).

Method 2 is HCOPE/HCPI with the empirical-Bernstein (Maurer and Pontil) interval on the same
differences, with the clipping level chosen on a fixed 1/20 of the certification split, following
Thomas et al. (2015).

Method 3 was withdrawn in v0.7. The self-normalised importance-sampling bound of Kuzborskij et al.
(2021) has a guarantee that assumes a one-step problem with one-hot 0/1 rewards, and its authors
leave MDPs open (`docs/anchors.md`). The self-normalised estimator is still represented by
method 4.

Method 4 is the percentile bootstrap of the weighted importance-sampling difference
($`B = 2{,}000`$).

Method 5 is the model-based bootstrap (Hanna et al., 2017).

Method 6 is the exact Dirichlet-posterior bound: the posterior
$`\mathrm{Dirichlet}(\alpha_0 + \text{counts})`$ on each $`P(\cdot \mid s, a)`$, with counts from
the whole dataset (both splits; `docs/derivations.md`, Corollary 1); $`M = 1{,}999`$ posterior
MDPs, each evaluated exactly; and $`\hat L`$ the $`k`$-th smallest $`\Delta`$ with
$`k = \lfloor \delta (M + 1) \rfloor`$ ($`k = 100`$ at $`\delta = 0.05`$), computed in exact
rational arithmetic from the decimal value of $`\delta`$, which makes the
matched-prior guarantee exactly $`\delta`$ for finite $`M`$ (Proposition 2). $`\alpha_0 = 1`$
(kept by the author). A posterior computed from the certification split only is an ablation.
The prior's support is every next state, in every family but G1. In G1 it is the set of next
states that the rules allow from $`(s, a)`$: the boards that one reply of the opponent can produce
after X's move, or the finished board itself (added in v0.16). A prior over all 3,381 boards would
need about $`2 \times 10^{11}`$ gamma draws per dataset, and the boards it would add have
probability zero under the rules of the game, which the method is given in the same way as the
reward function. H2 is decided on G4 alone, so no hypothesis's matched case changes; method 6's
results on G1 are reported as results for this prior.

Method 7 is the ensemble lower confidence bound: $`K = 10`$ tabular Q-estimates fitted on bootstrap
resamples, and the bound is the ensemble mean of $`\hat\Delta`$ minus $`z_{1-\delta}`$ times the
ensemble standard deviation. It has two variants, shared bootstrap targets and independent targets.

Method 10, added in v0.9, is a robust-model bound: the worst-case $`J`$ of $`\pi_c`$ minus the
best-case $`J`$ of $`\pi_b`$ over an $`L_1`$ confidence set around the maximum-likelihood kernel,
by $`H`$-step robust backward induction. The radius of a pair with $`N(s, a) > 0`$ visits is

```math
\sqrt{\frac{2}{N(s, a)} \Bigl(\log \frac{|S|\,|A|\, N_{\max}}{\delta} + |S| \log 2\Bigr)}
```

(Weissman et al., 2003, with a union bound over pairs, over the $`2^{|S|}`$ events and over the
$`N_{\max}`$ possible counts), capped at 2, and unvisited pairs get radius 2. On the event that the
true kernel is in the set, which has probability at least $`1 - \delta`$, the bound holds for every
policy at once, so it uses the whole dataset.

**Track B: methods that build their own policy with their own guarantee.**

Method 8 is $`\Pi_b`$-SPIBB (Laroche et al., 2019) with $`N_\wedge = 5`$, the value chosen on the
development families by the protocol of §7.2 on 2026-12-27 (`docs/hyperparameters.md`). Its
Theorem 2 gives $`\rho(\pi, M) \ge \rho(\pi_b, M) - \zeta`$ with probability $`1 - \delta`$, where
$`\rho`$ is the infinite-horizon discounted value and

```math
\zeta = \frac{4 V_{\max}}{1 - \gamma} \sqrt{\frac{2}{N_\wedge} \log \frac{2 |S|\,|A|\, 2^{|S|}}{\delta}} - \rho(\pi, \hat M) + \rho(\pi_b, \hat M), \qquad V_{\max} = \frac{R_{\max}}{1 - \gamma}.
```

Its bound on the improvement is $`-\zeta`$. Bootstrapped pairs are those with
$`N(s, a) < N_\wedge`$, as in the paper (its public code uses $`\le`$), and unseen pairs follow the
study's self-loop rule. It is scored on $`-\zeta`$ against $`J`$ (the study's target) and against
$`\rho`$ (its own target). Its guarantee needs $`\gamma < 1`$, so it is not run on G1, and Track B
is reported on the other families.

Method 9 was withdrawn in v0.9. Robust baseline-regret minimisation (Petrik, Ghavamzadeh and Chow,
2016) is NP-hard, and the paper's approximate algorithm is defined for a deterministic baseline
policy, while every baseline in this study is stochastic. Method 10 keeps a robust-model method in
the study.

**Baseline value.** $`J(\pi_b)`$ is not treated as known; every method bounds the difference
$`\Delta`$ from data (author's choice, §10).

**Data splitting.** Track A uses a 50/50 split: the first half for the candidate, the second half
for the bound. Methods 6 and 10 compute their bound from the whole dataset, as their entries state,
because their guarantees allow a candidate chosen on the same data; the candidate still comes from
the first half. Track B uses all data, as its guarantee assumes. Reuse of the same data for both
by the other methods is an ablation (§6).

## 5a. Exploratory extensions (specified before they are run)

The methods and the family in this section are exploratory. They decide no hypothesis of §3. They
are run on the development families first, and on held-out families only once, after the v1.0 tag,
together with the main held-out run. Each was specified here before any code for it was run on
study data.

**Method 11, uniform robust certificate on all data.** Method 10's confidence set holds for every
policy at once, so a candidate chosen on the same data needs no split and no correction
(Proposition 3 does not apply to a uniform bound). Method 11 uses the whole dataset for both steps.
Its candidate is the stationary policy that is greedy, with ties split uniformly, for the robust
optimal Q-function with $`H`$ steps to go: robust backward induction that maximises over actions
and minimises over the $`L_1`$ set of method 10 at $`\delta = 0.05`$. Its bound at each $`\delta`$
is method 10's bound for that candidate, computed on the whole dataset with the radius for that
$`\delta`$. It builds its own policy, so it is scored like Track B, on its own policy's
$`\Delta`$ under the study's target $`J`$. The comparison is with method 10 under the shared
candidate and the split: miss rate, power and the true improvement of the certified policy.

**Method 12, simulation-calibrated ensemble.** A parametric double bootstrap that picks the
ensemble's nominal level so that its miss rate is $`\delta`$ in a model fitted to the data. The
maximum-likelihood MDP $`\hat M`$ is fitted to the whole dataset with the study's self-loop rule
for unseen pairs. $`B = 100`$ synthetic datasets of the same size are drawn from $`\hat M`$ under
$`\pi_b`$; each goes through the whole Track A pipeline (split, shared candidate rule,
independent-target ensemble), and its truth is the exact $`\Delta`$ in $`\hat M`$. For every level
$`\delta'`$ in $`\{0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3\}`$ the simulated
miss rate is the share of synthetic datasets whose ensemble bound at $`\delta'`$ lies above that
truth. For a target level $`\delta`$ the calibrated level is the largest $`\delta'`$ whose
simulated miss rate is at most $`\delta`$, and the bound is the real ensemble's bound at that level
(the ensemble's bound at any level comes from the same ten members). If no $`\delta'`$ qualifies,
the method makes no claim. Because of its cost it is run with $`R = 200`$ datasets per cell, every
fifth replicate of the study's 1,000, so that they are shared with it. The
expectation, which is not scored: where $`\hat M`$ is close to the true MDP (large $`n`$, high
coverage) the miss rate comes close to $`\delta`$; where the data miss pairs that the candidate
reaches, $`\hat M`$ has the same gaps as the data, the simulation cannot see the error they cause,
and the miss rate stays above $`\delta`$.

**Family L1, linear MDPs with known features** (roadmap step 13), a development family. $`|S| = 60`$,
$`|A| = 4`$ and $`d = 6`$. Six next-state distributions $`\mu_k \sim \mathrm{Dirichlet}(0.1)`$ on
$`S`$, features $`\phi(s, a) \sim \mathrm{Dirichlet}(0.3)`$ on the $`d`$-simplex, and
$`P(\cdot \mid s, a) = \sum_k \phi_k(s, a)\, \mu_k`$; rewards $`R(s, a) = \phi(s, a)^\top \theta`$
with $`\theta_k \sim U[0, 1]`$; uniform start, $`\gamma = 0.9`$ and $`H = 50`$; 50 seeded draws per
cell, shared by every cell, as for F1. Values are exact, by the tabular core. The features
$`\phi`$ are given to the methods; $`\mu`$ and $`\theta`$ are not. The grid, the reference policy
and the shared candidate rule are those of F1 to F3, and every Track A method runs on it.

**Method 13, bootstrapped linear fitted-Q evaluation** (Hao et al., 2021), for L1 only. For a policy
$`\pi`$, finite-horizon fitted-Q evaluation on the certification split regresses, for
$`t = H - 1, \dots, 0`$, the target $`r + \gamma \sum_{a'} \pi(a' \mid s')\, \phi(s', a')^\top w_{t+1}`$
on $`\phi(s, a)`$ over every logged transition, by ridge regression with penalty $`10^{-6}`$ times
the number of transitions, with $`w_H = 0`$; the estimate of $`J(\pi)`$ is
$`\sum_s \rho_0(s) \sum_a \pi(a \mid s)\, \phi(s, a)^\top w_0`$. In a linear MDP the backup of a
linear function is linear in $`\phi`$, so the regression is well specified. The bound is the
$`\delta`$-quantile of $`\hat J(\pi_c) - \hat J(\pi_b)`$ over $`B = 200`$ resamples of whole
trajectories. Its checks follow §8a: it is exact when the data hold every transition in exact
proportion, and its miss rate is compared with $`\delta`$ on a problem with a known answer.

## 6. Design grid and ablations

The uniform weight in $`\pi_b`$ is $`\varepsilon \in \{0, 0.25, 0.5, 0.75, 0.9, 1.0\}`$. In v0.3 the
grid was $`\{0.01, 0.05, 0.1, 0.25, 0.5, 1.0\}`$; the exact table showed $`C^*`$ almost flat for
$`\varepsilon \le 0.1`$ (four nearly identical cells) and rising steeply towards uniform behaviour,
so the grid was moved to where coverage changes. Exact $`C^*`$ (`scripts/coverage_table.py`,
computed 2026-12-22, before any method was run):

| Family | ε = 0 | 0.25 | 0.5 | 0.75 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|
| F2 | 7.2 | 10.0 | 24.3 | 73.5 | 164.6 | 302.9 |
| F3 | 2.0 | 11.1 | 59.4 | 353.5 | 1,133.7 | 2,609.2 |
| F1, median of 50 draws | 4.7 | 5.5 | 6.5 | 8.5 | 10.1 | 11.5 |
| F1, share of draws with C* ≥ 10 | 0.00 | 0.00 | 0.08 | 0.24 | 0.52 | 0.66 |

The number of trajectories is $`n \in \{50, 200, 1{,}000, 5{,}000\}`$. The discount and horizon
are $`\gamma = 0.9`$ and $`H = 50`$ for F1 to F3 and G2 to G7, and $`\gamma = 1`$ and $`H = 9`$ for
G1 (author's choice, §10). Rewards are deterministic in the primary grid. Each
(family, $`\varepsilon`$, $`n`$) cell has $`R = 1{,}000`$ independent datasets, so the Wilson
half-width at a rate of 0.05 is about 0.014.

The ablations are run on development families, then repeated once on held-out families after
v1.0: data reuse against splitting; shared against independent ensemble targets; Dirichlet prior
strength $`\alpha_0 \in \{0.1, 1, 10\}`$; $`\gamma \in \{0.8, 0.95\}`$; and Gaussian reward
noise with standard deviation 0.1 times the reward range. Prior misspecification (true transitions
drawn with concentration 0.1 and 10 while the method assumes 1) is not an ablation but the two
misspecified arms of H2, specified in §3.

How the ablations are run on the development families (added in v0.14, with the development study
in view). Each runs $`R = 200`$ datasets per cell, every fifth replicate of the main study's 1,000,
so that every dataset, and every draw of F1, is shared with the main study and each ablation is
compared with the main study dataset by dataset; at a rate of 0.05 a cell's Wilson half-width is
then about 0.03, and pooled over a family's 24 cells about 0.006. In the data-reuse ablation the
candidate is chosen on the whole dataset and every Track A method certifies on the whole dataset.
In the prior-strength ablation method 6 runs with $`\alpha_0 = 0.1`$ and $`10`$. In the discount
ablation every method runs at $`\gamma = 0.8`$ and $`0.95`$ with $`H = 50`$, with the reference
policy, the behaviour policies and $`C^*`$ recomputed for the new discount, so the datasets differ
from the main study's. In the reward-noise ablation the noise has standard deviation 0.1 times the
range of one step's reward and is added to the logged rewards after the trajectories are drawn, so
states and actions are the main study's; methods 5 to 8 and 10 use the known reward function and
never read logged rewards, so their bounds cannot change (`tests/test_runner.py`), and only methods
1, 2 and 4 are rerun. Methods keep their positions, and so their random streams, wherever an
ablation keeps them.

## 7. Procedure

### 7.1 Timing pilot

One small run (F1 and F3, methods 1, 6 and 7, $`R = 200`$, all $`\varepsilon`$,
$`n \in \{50, 1{,}000\}`$) measures run time and checks the pipeline. Its rates are logged but
cannot change any hypothesis or threshold. It was run on 2026-12-26 with every method then
implemented (`docs/pilot.md`): 4,800 datasets in about 8 minutes on 4 cores. It found the design
problem recorded under v0.6 in the change log; no threshold or hypothesis direction was changed on
the basis of any method's rates.

The cost of the held-out run was then measured without using any held-out family (v0.16): every
main-study method and method 11 ran on random stand-in MDPs with each held-out family's numbers of
states and actions, discount and horizon (for G1 also its numbers of valid pairs and transitions),
drawn from seeds that no family uses, one dataset at each $`n`$ on one core
(`scripts/heldout_cost.py`). The time per dataset was at most 0.6 s for G2 and G4, 0.8 s for
G3, 2.1 s for G6, 3.8 s for G5, and about 20 s for each of G7 and G1, with at most 0.7 GB of
memory. The slowest single method was method 6 on the G7 stand-in, at up to 18.7 s. At
$`24{,}000`$ datasets per family the main held-out run takes about 75 hours on 4 cores, of which G1
and G7 take about 65. Because a method that exceeds the 60 s limit of §8 counts as failing, the
held-out run is made only on machines on which the slowest stand-in method takes at most 30 s, as
measured by the same script on the same machine, and each part records that measurement.

The ablations of §6 and method 12, which are repeated once on the held-out families after v1.0
with $`R = 200`$ datasets per cell (every fifth replicate, as on the development families), were
costed the same way (v0.17), with the script's per-method times and, for method 12, its own run
on each stand-in at $`n = 50`$ and $`5{,}000`$. Method 12 took at most 7.5 s per dataset. On
4 cores the two discount ablations take about 30 hours, data reuse about 15, the two prior
strengths about 21 (method 6 dominates G1 and G7), reward noise under one, and method 12 about 8.
With the main run, the held-out programme is about 147 hours on 4 cores, of which G1 and G7 take
about 125.

### 7.1a Development study

The development study (roadmap step 10) is run before the freeze: every method on every cell of F1
to F3, with $`R = 1{,}000`$ datasets per cell, and no held-out family. Its results are exploratory
and decide no hypothesis. It is scored against the theory prediction of `docs/derivations.md`
§3.3, which was committed before it was run. Because it comes before the freeze, any change to this
document made after it was made with its results in view, and the change log says so for each such
change.

### 7.2 Hyperparameter protocol

Each method gets the same budget of at most 8 configurations, evaluated on F1 to F3 only. The
chosen configuration is the one with the highest power among configurations whose development BMR
Wilson upper bound is at most $`\delta`$; if none qualifies, the one with the lowest BMR. This rule
is fixed here so it cannot be chosen after seeing held-out results.

Methods 1, 2, 4, 5, 6, 7 and 10 have no free hyperparameter left: their sample sizes
($`B`$, $`M`$, $`K`$), splits of $`\delta`$ and priors are fixed in §5, so each has one
configuration. SPIBB's $`N_\wedge`$ is chosen from $`\{5, 7, 10, 15, 20, 30, 50, 100\}`$ (the grid
of its paper without 70) on every development cell with $`R = 200`$. Because $`-\zeta`$ is far below
zero at these sizes, every $`N_\wedge`$ is expected to have power 0, and the rule above would then
not separate them. Ties are broken by the rule's counterpart for a method that builds its own
policy: the highest mean true improvement $`J(\pi) - J(\pi_b)`$ among configurations whose rate of
$`J(\pi) < J(\pi_b)`$ has Wilson upper bound at most $`\delta`$, or if none qualifies, the lowest
such rate. This tie-break was written before the search was run.

### 7.3 Randomness

Every dataset is generated from a counter-based seed (numpy's `SeedSequence` with spawn keys) built
from a fixed root, the family, the index of $`\varepsilon`$, the index of $`n`$ and the replicate
(`offcal.runner.run_dataset`). The seed does not depend on the method, so all methods see identical
datasets in every cell, and it differs between cells, so datasets in different cells are
independent: a dataset at one $`n`$ is a fresh draw, not an extension of the dataset at a smaller
$`n`$. Each method's own randomness comes from a second root with the same keys and the method's
index. For F1, G3 and G6 the 50 MDP draws are seeded by draw index alone and shared by every cell;
for G4 each dataset's MDP is seeded with the dataset's own keys (§3).

**Compute backend** (added in v0.15). The batched exact evaluations of methods 5 to 7, which take
most of the run time, may run on a GPU through PyTorch instead of numpy (`offcal.backend`). Every
random draw (datasets, bootstrap resamples, posterior kernels) is still made by numpy on the CPU
from the generators of this section, so the draws are identical whatever the backend; only the
arithmetic of the evaluation moves, in float64, and its results agree with numpy's to rounding.
Before the change was used, the PyTorch path was checked against finished numpy results: on 24
datasets from three finished parts every bound agreed to within $`1.2 \times 10^{-15}`$ of the
value range and no certification or miss changed (`scripts/check_backend.py`), and 200 datasets of
the linear family's first cell, rerun through it, gave rows whose canonical digest equals that of
the finished numpy rows. Every part records
the backend it ran on (`results/raw/<part>.backend`), and a run may be split across sessions and
machines, resuming dataset by dataset (`offcal.parts`). Each dataset's rows are written in one
write; on resuming, a dataset counts as written only if it has exactly one row for each of the
part's methods, any other rows are removed and rerun, a dataset with two rows for one method stops
the run, and a part's completion marker holds the canonical digest of its file and is checked
before the part is treated as finished (v0.18).

**Sparse models** (added in v0.16). Methods 5 to 7 hold a batch of 2,000 kernels as dense
$`(S, A, S)`$ arrays, which takes 3 GB at $`|S| = 251`$ (G7) and cannot be stored at
$`|S| = 3{,}381`$ (G1, 0.8 GB per kernel). Above 100 states every model-based computation (the
shared candidate, methods 5 to 7, 10, 11 and 12) therefore holds a maximum-likelihood kernel as its
observed transitions plus the self-loop of each unvisited pair, which is all the probability it
has (`offcal.sparsemodels`). The random draws are the dense code's, in the same order, and only the
order of summation changes. Method 6's prior over all next states is dense by definition; above
100 states it is drawn and evaluated in chunks of 100 samples, again with the same draws. Every
development family and G2 to G6 have at most 64 states and keep the dense code. With the sparse
path forced on F1, F2, F3 and L1, the candidate policies are identical and every bound of methods
5, 6, 7 and 10 agrees with the dense code to within $`10^{-10}`$ of the value range, as do those of
methods 11 and 12 on F1 and F2 (`tests/test_sparsemodels.py`).

### 7.4 Held-out run

The held-out run is made once, in full, after the v1.0 tag. Every cell and every method is
reported, including failures and crashes.

## 8. Analysis plan

**Failures.** A method that raises an error, returns a bound that is NaN or $`+\infty`$, or exceeds
60 s on a dataset is counted as not certifying. A bound of $`-\infty`$ is a valid answer meaning
"no claim" and is not a failure. Failures are reported per cell and method. Because that convention
favours a failing method on FIR and BMR, every such table is repeated with failures counted as
false certifications and as misses; a hypothesis whose verdict differs between the two is reported
as inconclusive.

Per-cell BMR and FIR are reported with Wilson 95% intervals and with
$`\Pr(\Delta \le \tau_{\mathrm{num}})`$, with figures of the BMR against $`C^*`$ and against $`n`$
for each method. H1 to H4 are each a single preregistered decision, so no further multiplicity
correction is applied to them; per-cell statements outside H1 to H4 are exploratory and use
Bonferroni-adjusted intervals within each figure. Calibration curves are drawn with the
$`\mathrm{BMR} = \delta`$ diagonal, and power and bound tightness are reported per cell.
Everything is reported for both tracks; Track B is also scored on its own guarantee
$`\rho(\pi) \ge \rho(\pi_b) - \zeta`$.

## 8a. Threats to validity

**Implementation errors.** Each method passes three anchor checks before it enters the study
(`docs/anchors.md`): its bound equals the published formula written out independently, it agrees
with an independent reference implementation where one exists, and its error rate on a problem
with a known answer matches its guarantee. A published number is also reproduced wherever the
source specifies its experiment fully. The exact core is tested against rational arithmetic, brute
force and an independent tic-tac-toe solver. Planted-bug (mutation) checks of the exact core were
run on 2026-12-18 and are rerun on the certification code before the freeze
(`scripts/mutation_check.py`); every surviving mutant is examined and recorded.

**Candidate rule.** BMR and FIR depend on how the candidate is chosen. The primary candidate rule
is fixed in §5; a pessimistic candidate rule is run as a secondary, exploratory analysis.

**Choice of families.** Development and held-out families differ in structure and size, and the
held-out families are fixed here, before any method runs on them.

**External validity.** Tabular results need not transfer to function approximation; H4 and the
linear-MDP step (roadmap step 13) address this.

**Analytic flexibility.** Every threshold, grid value and decision rule is fixed in this document
before the held-out run.

**Kinds of guarantee.** The methods claim different things: a Bayesian prior-averaged level
(method 6), finite-sample distribution-free validity (methods 2, 9, 10 and 11), asymptotic
validity (methods 4, 5 and 13), an approximation (methods 1 and 12) or nothing (methods 7 and 8).
`docs/derivations.md` §5 lists them. The study measures every method's empirical miss rate on the
evaluated families; a miss rate above $`\delta`$ contradicts a theorem only for the methods with a
finite-sample guarantee whose assumptions hold in that family. The reward-noise ablation makes
returns unbounded, so it does not test method 2's theorem.

**Numerical exactness.** True values are computed by dynamic programming in double precision on
the known MDP. Before a miss is counted, the distance between the bound and the true improvement
is compared with the rounding error of the value computation (below $`3 \times 10^{-13}`$ of the
value range against rational arithmetic and between CPU and GPU); in the development study no
finite bound came within $`10^{-12}`$ of the value range of the truth (`docs/derivations.md` §5).
The held-out report states the same count.

## 8b. Deviations

Any change after the v1.0 tag is recorded in a dated "Deviations" section with its reason, and
every result it affects is labelled as deviating from the preregistration.

## 9. Theory

`docs/derivations.md` proves that, when test MDPs are drawn from the prior the posterior uses, the
prior-averaged probability that the posterior bound lies above the true $`\Delta`$ (its BMR) is at
most $`\delta`$ (Proposition 1), and at most $`\lfloor \delta (M + 1) \rfloor / (M + 1)`$ when the
bound is the order statistic of $`M`$ exact posterior draws (Proposition 2); FIR is bounded by the
same quantity. When the posterior law of $`\Delta`$ has no atoms the second statement is an
equality: the matched BMR is exactly $`\lfloor \delta (M + 1) \rfloor / (M + 1)`$, which is 0.05 at
$`M = 1{,}999`$ and $`\delta = 0.05`$. This is why H2's matched arm is an equivalence test (§3). Neither needs data splitting. For a fixed MDP there is no guarantee; at most a prior
mass $`\eta`$ of MDPs can have a BMR above $`\delta / \eta`$.

## 10. Author decisions (settled 2026-12-18)

| # | Decision | Choice | Why it matters |
|---|---|---|---|
| 1 | Low-coverage threshold and "over-confident" threshold in H1 | C* ≥ 10, rate > 0.10 (BMR since v0.6, FIR before) | Defines the primary claim |
| 2 | J(π_b) known or estimated | Estimated (bound Δ directly) | Treating it as known hides one source of error and makes results incomparable with HCPI as deployed |
| 3 | Reference policy π_ref | Softmax of Q*, halfway in value | Sets what "behaviour" looks like and drives C* |
| 4 | Horizon and discount | γ = 0.9, H = 50 (γ = 1, H = 9 for tic-tac-toe) | Longer horizons make importance weights explode, which favours model-based methods |
| 5 | Dirichlet prior strength | α₀ = 1 | Sets how informative the Bayesian method is |

## Change log

**0.1 (2026-12-18).** First draft.

**0.2 (2026-12-20).** §9 proved in `docs/derivations.md`; method 6 now uses the finite-sample
order statistic from Proposition 2. The five defaults in §10 were kept by the author.

**0.3 (2026-12-20).** H1 decided on six held-out families (G5 and G6 added; G4 also counts) with a
symmetric rule around $`\tau = 0.10`$ and its operating characteristics; Wilson pooling stated;
minimum low-coverage data per family; method 6 uses $`M = 1{,}999`$ and the whole-data posterior;
failure handling; threats to validity; deviations policy.

**0.4 (2026-12-22).** Exact specifications of F1 to F3 (F3 redesigned so that the far reward is
optimal); reference-policy details; the $`\varepsilon`$ grid moved to where $`C^*`$ varies, with the
exact table; the minimum-data rule rewritten for the direction in which $`C^*`$ grows; the
random-family protocol (50 draws per cell, per-draw $`C^*`$). All of this uses only
method-independent quantities.

**0.5 (2026-12-23).** Exact specifications of G1 to G6; G4 uses one draw per dataset in every
analysis (v0.4 listed it with the 50-draw families, contradicting §4.2); $`\pi^*`$ for
$`\gamma = 1`$ defined by the $`H`$-step Q-function; H1 thresholds stated for $`m`$ families. Exact
held-out coverage showed that G4 can never reach $`C^* \ge 10`$ (largest value 5.9 over 1,000
draws: dense transitions and a uniform start spread every policy's occupancy), so it leaves H1
under the minimum-data rule and serves H2 only. G7 was added so that H1 is again decided on six
families; it was fully specified in this version before any value or coverage was computed on it.
No certification method has run on any held-out family.

**0.6 (2026-12-26).** The primary metric changed from FIR to the bound-miss rate
$`\mathrm{BMR} = \Pr(L > \Delta)`$, in H1 to H4, the hyperparameter protocol and the analysis plan;
FIR stays as a secondary metric, and the thresholds are unchanged. The reason: in the development
pilot (§7.1) the shared candidate improved on the behaviour policy in all 4,800 datasets (smallest
improvement 8% of the value range), so FIR was zero for every method by construction and H1 could
not have been supported whatever the methods did. That fact depends only on the candidate rule and
the families. The pilot's method-level miss rates on F1 and F3 were seen before this change; the
held-out families have still not been used by any method. Also, methods now receive the reward
function, not the expected-reward table, which leaked information about $`P`$ in families with
entry rewards, and the candidate's value for untried pairs uses the smallest possible one-step
reward. Neither change affects F1 or F3.

**0.7 (2026-12-26).** Method 3 withdrawn (its guarantee does not cover $`H`$-step MDPs). The rule
that each method reproduce a published number is replaced by three anchor checks, because none of
the published experiments for methods 1, 2, 4 and 5 is specified fully enough to rerun (sources and
checks in `docs/anchors.md`). Method 2's clipping level is restricted to $`c \ge 1`$, as in its
source; on the 4,800 pilot datasets it still certifies none and misses none. The ensemble variant
that decides H1 is recorded as open.

**0.8 (2026-12-26).** The independent-target ensemble decides H1; the shared-target variant is a
secondary analysis. The choice was made after the development pilot had been seen, in the direction
that makes H1 harder to support (reasons in §3).

**0.9 (2026-12-27).** SPIBB specified (§5, method 8), with the bootstrapping rule of the paper and
its bound $`-\zeta`$; its gridworld reproduced (`docs/anchors.md`). Method 9 withdrawn and method
10, a robust-model bound with exact validity, added (§5). §7.2 states which methods have
hyperparameters, SPIBB's grid and a tie-break, written before the search was run.

**0.10 (2026-12-27).** A review before the freeze; no held-out family was used. The document is set
as prose with GitHub's mathematics syntax, with its meaning unchanged except for the following
points. The shared candidate rule is given its $`\gamma = 1`$ form, which G1 needs and which the
code lacked. SPIBB's $`N_\wedge = 5`$, chosen by the protocol of §7.2, is recorded, and SPIBB is not
run on G1, where its guarantee is undefined. The data-splitting paragraph now names the two Track A
methods that bound on the whole dataset, as their entries already said. §8 states that a bound of
$`-\infty`$ is a valid "no claim", not a failure, and scores Track B's own guarantee on $`\rho`$, as
§5 already said, not on $`J`$. H2 names the concentration bounds it is compared with (methods 1, 2
and 10) and H3 names its methods (1 and 2). §7.2 states the budget as at most 8 configurations, so
that it agrees with the methods that have one. The freeze rule adds the planted-bug check of §8a.

**0.11 (2026-12-27).** A second review before the freeze; no held-out family was used. H2's
decision rule is replaced. In the matched case Proposition 2 makes the bound-miss rate exactly
$`\delta`$, so the earlier rule (Wilson upper bound at most $`\delta`$) would have supported a
correct implementation with probability about 0.02 and rejected it with probability about 0.025
(`scripts/h2_operating_characteristics.py`). The matched arm is now an equivalence test with margin
0.01, with its operating characteristics; the misspecified arms, the cells and datasets of each
arm, the family their MDPs come from and the power comparison (paired, with a non-inferiority
margin, against each concentration bound) are stated. G4 now gives every dataset of every cell its
own MDP draw, so that H2's datasets are independent. §3 and §7.3 state how datasets are seeded and
that datasets in different cells are independent, and that the intervals of the random families of
H1 are conditional on their 50 draws, with a draw-clustered interval as a secondary analysis. §9
states the equality case. Prior misspecification moves from the ablations to H2, where it already
served.

**0.12 (2026-12-27).** The development study is moved before the freeze (§7.1a), at the request to
continue without freezing. Every later change to this document is therefore made with its results
in view and is marked so. This version was written before the study was run and changes nothing
else.

**0.13 (2026-12-27).** Section 5a adds three exploratory methods (11, 12 and 13) and the linear
development family L1, from roadmap steps 12 and 13, which were planned for after the freeze and
are brought forward so that they can be run on the development families before it. They decide no
hypothesis. This version was written while the development study was running: the rows of F3, F1
and the first cell of F2 existed, and F3's miss rates had been looked at. No hypothesis, threshold
or existing method changed.

**0.14 (2026-12-28).** §6 states how the ablations are run on the development families: 200
datasets per cell shared with the main study, the exact change each ablation makes, and why the
reward-noise ablation reruns methods 1, 2 and 4 only. Written after the development study and
method 11's run had been seen; it changes no hypothesis, threshold or main-study method. Method
12's 200 datasets per cell are, likewise, every fifth replicate of the study's (§5a), so that they
are shared with it.

**0.15 (2026-12-28).** §7.3 allows the batched evaluations to run on a GPU, with the random draws
unchanged, and records the check of the GPU path against finished results. Nothing else changes.

**0.16 (2026-12-28).** Measuring the cost of the held-out run on stand-ins (§7.1) showed that the
dense kernels of methods 5 to 7 cannot be stored for G1 and take 3 GB per dataset for G7. §7.3
adds the sparse path above 100 states, with its check against the dense code, and method 6's prior
in G1 is restricted to the next states the rules allow (§5). §7.1 records the measured cost and
runs the held-out run only on machines where the slowest method takes at most half the 60 s limit.
No held-out family was used, and no hypothesis, threshold or development result changes.

**0.17 (2026-12-30).** §7.1 adds the cost of the held-out ablations and of method 12, measured on
the same stand-ins as v0.16. Written after every development result, including the linear
family, had been seen; it changes no hypothesis, threshold, method or family, and no held-out
family was used.

**0.18 (2026-12-30).** Written after an outside review of the code and design, before any
held-out family was run through a certification method. (i) G4's reference policy is now drawn
independently of its transitions (§4.2). In v0.17 it was the softmax of the draw's own optimal
values, so the logged actions carried information about the transitions and the Dirichlet
posterior of the counts was not the posterior that Proposition 2 is about; `docs/derivations.md`
(A2) now states the condition and the joint law explicitly. With the new policy G4 meets the
minimum-data rule (5,988 low-coverage datasets), so H1 is decided on seven families with the
thresholds 5 and 4, and its operating characteristics in §3 are recomputed for $`m = 7`$; H2's
rules do not change. (ii) The shared candidate gave weight to an untried action when a tried
action's estimated value tied with the floor given to untried pairs, which §5 already excluded;
the code now follows §5. This changed the candidate in 31 of 201,600 development datasets (24 of
the main study's, all at $`n = 50`$ on F2 and F3), which were rerun; no certification or miss
changed at any level. (iii) Method 6's rank $`k = \lfloor \delta (M + 1) \rfloor`$ is computed in
exact rational arithmetic from the decimal $`\delta`$; at every level and sample size the study uses
the rank is unchanged. (iv) A part of a run counts a dataset as written only when it has a row for
every one of its methods, and a completion marker must match its file (§7.3). (v) §8a adds the
kinds of guarantee and the check of numerical exactness.
