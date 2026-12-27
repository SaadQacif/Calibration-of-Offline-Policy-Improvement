# Preregistration: calibration of offline policy-improvement claims

| | |
|---|---|
| Version | **0.9, draft, not frozen** |
| Date of this draft | 2026-12-27 |
| Author | Saad Qacif |
| Freeze rule | Frozen as v1.0, dated and tagged in git, after (i) every method's anchor checks are recorded (`docs/anchors.md`) and (ii) the timing pilot of §7.1 has run on development families only. Nothing in §4.2 (held-out families) is run through any certification method before the v1.0 tag exists. |

Choices marked "author's choice" are listed in §10; they were settled on 2026-12-18. Numbers in
§3 are reproduced by `scripts/h1_operating_characteristics.py`.

---

## 1. Question

When an offline method states, at nominal level δ, that a new policy improves on the behaviour
policy that collected the data, how often is the statement false? How does that rate depend on
how well the data cover the new policy, and on how much data there is? Which families of methods
keep their nominal guarantee, which are over-confident, and which are so conservative that they
almost never make a claim?

## 2. Definitions

**MDP and target.** A finite MDP M = (S, A, P, R, ρ₀, γ, H) with expected reward R(s, a). The value
of a stationary policy π is the finite-horizon discounted return

  J(π) = E[ Σ_{t=0}^{H−1} γᵗ r_t ],  s₀ ~ ρ₀, a_t ~ π(·|s_t), s_{t+1} ~ P(·|s_t, a_t).

J is computed exactly by backward induction. Data are trajectories of exactly H steps, so every
estimator targets the same quantity that the ground truth measures. (Using an infinite-horizon
target with truncated trajectories would mix truncation bias into the calibration error; this
choice removes it. Episodic MDPs with absorbing zero-reward terminal states have J equal to the
infinite-horizon value whenever H is at least the longest episode.)

**Behaviour policy and coverage.** π_b = (1 − ε)·π_ref + ε·uniform over valid actions, where π_ref
is a fixed reference policy of each MDP (§4.3). The discounted occupancy of π is
d^π(s, a) = Σ_t γᵗ Pr_π(s_t = s, a_t = a) / Σ_t γᵗ. The coverage of a cell is the single-policy
concentrability of the optimal stationary policy π*:

  C* = max_{(s,a): d^{π*}(s,a) > 0} d^{π*}(s, a) / d^{π_b}(s, a),  (= ∞ if π_b misses any (s, a) that π* uses).

C* is a property of the cell (MDP, ε), computed exactly and fixed before data are drawn. The
concentrability of each data-dependent candidate, C(π_c), is recorded per dataset as a secondary
covariate.

**Dataset.** D = n independent H-step trajectories of π_b in M.

**Claim.** Every method in Track A (§5) is reduced to the same claim: a one-sided (1 − δ) lower
bound L(D) on the improvement Δ = J(π_c) − J(π_b). The method **certifies** iff L(D) > 0. Track B
methods (§5) are scored both on this claim and on their own published guarantee.

**False improvement.** A certification on a dataset where the true Δ ≤ τ_num, with numerical
tolerance τ_num = 10⁻⁹ × (value range). Ties count as false because the claim is strict.

**Value range.** V_range = J*_max − J*_min, the largest and smallest values of J over all
(possibly non-stationary) policies, both computed by backward induction.

**Primary metric: bound-miss rate (BMR).** BMR = Pr_D(L(D) > Δ), over the randomness of
the dataset, including the candidate's dependence on D: how often the stated lower bound lies
above the true improvement. A one-sided level-δ lower bound promises BMR ≤ δ in every cell,
whether or not the candidate improves, so BMR ≤ δ is the calibration criterion. The posterior
guarantee of §9 is a bound on exactly this quantity.

**False-improvement rate (FIR)**, now secondary: FIR = Pr_D(certify ∧ Δ ≤ τ_num). It never
exceeds BMR (up to the numerical tolerance τ_num), because a false certification has
L > 0 ≥ Δ. FIR is informative only where the
candidate often fails to improve; in the development pilot the shared candidate improved in every
dataset (`docs/pilot.md`), so FIR was zero by construction, which is why it is not the primary
metric (change log, v0.6). Pr(Δ ≤ τ_num) is reported for every cell so that FIR can be read
against it.

**Secondary metrics.**
* *False-claim share* = Pr(Δ ≤ τ_num | certify), what a practitioner who sees a certificate
  experiences. It can exceed δ even for a calibrated method; it is reported, never tested against δ.
* *Power* = Pr(certify | Δ ≥ 0.1 · V_range).
* *Calibration curve*: BMR against nominal δ ∈ {0.01, 0.05, 0.10, 0.20}, and FIR alongside.
* *Certification rate* = Pr(certify), unconditional.
* *Bound tightness*: E[Δ − L(D)] over certified datasets.

## 3. Hypotheses and decision rules

Confirmatory tests use the held-out families (§4.2) only. Development families are used to fix
the design and are reported as exploratory. Each hypothesis has three possible outcomes:
**supported**, **rejected** or **inconclusive**. All intervals are Wilson 95% score intervals
(z = 1.959964) over independent datasets. When cells are pooled, the pooled count is a sum of
independent Bernoulli variables with possibly different means; its variance is at most that of a
binomial with the same mean, so the Wilson interval on the pooled proportion is conservative.

**H1 (primary).** Ensemble lower-confidence-bound certification at δ = 0.05 is over-confident
under low coverage. *Method:* the ensemble with **independent targets** (method 7, §5) decides
H1. The shared-target variant is reported with the same statistic and rule as a secondary
analysis that cannot change the verdict. Reasons: independent bootstrap members are the standard
construction of an ensemble confidence bound, while shared targets are a known shortcut that
removes most of the spread by design; and in the development pilot the independent variant had
the lower miss rate (0.12 against 0.43 pooled), so choosing it makes H1 harder, not easier, to
support. Fixing one variant also avoids testing two and keeping the better result.
*Statistic.* For each held-out family G1 to G7 that meets the minimum-data rule below, the BMR
pooled over all cells with C* ≥ 10 (at least 2,000 datasets per family). A family is classed **above** if its
Wilson lower bound exceeds τ = 0.10, **below** if its Wilson upper bound is under τ, and
unresolved otherwise.
With m families taking part, H1 is *supported* if at least ⌈2m/3⌉ are above and *rejected* if
at least ⌈m/2⌉ are below (4 and 3 when m = 6; the two cannot both hold). *Inconclusive* otherwise. Thresholds C* ≥ 10 and τ = 0.10 were kept
by the author on 2026-12-18.
*Operating characteristics* (exact binomial computation, 2,000 pooled datasets per family, m = 6
families at the same true BMR):

| True BMR | 0.05 | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 | 0.13 |
|---|---|---|---|---|---|---|---|
| Pr(supported) | 0.000 | 0.000 | 0.000 | 0.000 | 0.086 | 0.928 | 1.000 |
| Pr(rejected) | 1.000 | 0.996 | 0.272 | 0.000 | 0.000 | 0.000 | 0.000 |

So the rule cannot return a wrong verdict when the truth sits at the threshold, and decides
correctly once the true rate is about 0.02 away from it. (The rule in v0.2 rejected only if every
family's upper bound was ≤ 0.05; its rejection probability was about 0.02 even for a method
exactly at a rate of 0.05, so it was replaced.)
*Minimum data.* Each family needs at least 2,000 datasets in its low-coverage set. In every
development family C* grows with ε, because π_ref leans towards π* and mixing in uniform actions
dilutes that (table in §6), so low coverage sits at the near-uniform end of the grid. If a held-out
family falls short, its ε grid gains 0.95 and 0.99; if it still falls short, it is dropped from
H1 and the thresholds above apply to the m families left. C* does not depend on any method or on data, and the table is
computed before any method runs (roadmap step 4), so this rule cannot bias H1.
*Random families.* For F1, G3 and G6 each cell's R = 1,000 datasets come from 50 seeded MDP
draws, 20 datasets per draw. For G4 every dataset has its own draw, as H2's prior average needs
(draw i serves dataset i of every cell). C* is computed for each draw, and a dataset belongs to
the low-coverage set when its own draw has C* ≥ 10 at that ε.

**H2.** The exact Dirichlet-posterior bound is calibrated when the test MDPs are drawn from its
own prior, and degrades gracefully under misspecification.
*Matched case.* Family G4 (§4.2), whose MDPs are drawn from exactly the prior the method uses.
*Supported* if the prior-averaged BMR has Wilson upper bound ≤ δ (matched) and ≤ 2δ under each
preregistered misspecification (§6), and its power is at least that of the best concentration
bound at the same (n, ε). *Rejected* if the matched-case Wilson lower bound is > δ. Otherwise
inconclusive. (The matched-case claim is also a theorem, see §9; a rejection would indicate an
implementation error, and the analysis would stop until it is found.)

**H3.** Concentration-bound methods (HCOPE / HCPI family) are calibrated but under-powered at
realistic n.
*Supported* if, in every held-out family, their BMR Wilson upper bound is ≤ δ and their power is
< 0.20 at every n ≤ 1,000. *Rejected* if either the BMR Wilson lower bound is > δ in any family,
or the power is ≥ 0.20 at some n ≤ 1,000 in all families. Otherwise inconclusive.

**H4 (transfer, continuous phase).** The ranking of method families by BMR in the tabular study
is preserved on continuous-control datasets (Kendall τ > 0, stratified-bootstrap 95% CI excludes
0). The continuous phase receives its own dated addendum to this document, frozen before any
continuous run; nothing in H4 is final in this draft.

**Exploratory (no decision rule).** Whether BMR is monotone in C* within each method family
(conjecture); whether reusing the candidate-selection data for certification inflates BMR
(selection-bias ablation).

## 4. MDP families

### 4.1 Development families (used to fix the design)
* **F1 random sparse MDPs.** |S| = 20, |A| = 4, each P(·|s, a) supported on 3 random next states
  with Dirichlet(1) weights; rewards R(s, a) ~ U[0, 1]; uniform start state; 50 seeded draws per
  cell (`offcal.families.f1`).
* **F2 gridworld with traps.** 6×6 grid, start top-left, goal (+1) bottom-right, traps (−1) at
  (1, 3), (3, 1) and (4, 4); the intended move happens with probability 0.9, otherwise one of the
  other three moves (0.1/3 each); absorbing terminals; reward paid on entering.
* **F3 chain.** 10 states, start at the left end. "Forward" moves right with probability 0.8 and
  otherwise stays; in the last state it stays and pays 1. "Back" returns to the start and pays
  0.05. Going forward is optimal at γ = 0.9 (J = 3.05 against 0.25 for uniform behaviour), but a
  behaviour policy that often goes back rarely reaches the far end (hard exploration).

### 4.2 Held-out families (implemented and unit-tested for exact values only, no method runs before v1.0)
* **G1 tic-tac-toe.** The learner plays X against the uniform random opponent; the opponent's
  move is folded into the transition (3,381 states, 958 of them finished games). Reward is X's
  utility (+1, 0, −1) on reaching a finished board; data record the realised outcome. Exact
  values are checked against an independent game-tree computation in exact fractions (187/630
  for uniform play, 191/192 for the best reply) and against the author's earlier enumeration
  (0.9948 for the best reply), reimplemented here from the rules under MIT (`offcal.tictactoe`).
* **G2 river-swim-type MDP** (after Strehl and Littman, 2008), 6 states, start at the left end.
  "Left" moves one state left (state 0 stays) and pays 0.005 in state 0. "Right" from state 0
  moves right with probability 0.4, else stays; from an interior state moves right 0.35, stays
  0.6, is pushed left 0.05; in the last state stays 0.6, is pushed left 0.4, and pays 1.
* **G3 random sparse MDPs** as F1, but |S| = 30, |A| = 3, a different generator seed stream, and
  rewards ~ Beta(2, 5).
* **G4 prior-matched MDPs.** |S| = 15, |A| = 3, every P(·|s, a) drawn from a dense
  Dirichlet(α₀ · 1) over all next states, rewards ~ U[0, 1] drawn once per MDP and given to every
  method as known, so that transitions are the only unknown; uniform start state. A fresh MDP is
  drawn for every dataset. This is the matched case of H2; it counts for H1 only if it meets the
  minimum-data rule.
* **G5 two-room gridworld.** 8×8 grid; a wall fills column 4 except a one-cell door at row 4;
  start (0, 0), goal (+1) at (7, 7) in the far room, absorbing; the intended move happens with
  probability 0.8, otherwise one of the other three (0.2/3 each); moving into the border or the
  wall leaves the agent in place; step cost −0.01.
* **G6 large sparse MDPs.** |S| = 50, |A| = 5, each P(·|s, a) supported on 2 random next states,
  rewards ~ U[−1, 1], its own generator seed stream.
* **G7 pressure-driven pipe network** (added in v0.5, specified here before any computation on
  it). Three junctions in series between a pump and a consumer, each with pressure
  p_j ∈ {0, …, 4}; a flag recording whether the consumer was served on the last step; and one
  absorbing burst state: 5³ · 2 + 1 = 251 states. The action is the pump setting u ∈ {0, 1, 2}.
  One step, in this order: (1) the pump adds u units at junction 1, capped at 4; (2) each
  junction at pressure 4 bursts independently with probability 0.3, and any burst moves to the
  burst state; (3) each pipe j → j + 1 with p_j > p_{j+1} carries one unit with probability 0.7,
  independently and all at once; (4) the consumer draws one unit from junction 3 with
  probability 0.6 if p_3 ≥ 1, and the flag records whether it did. Rewards: +1 for a served step,
  −5 on bursting, −0.1 · u for pumping; data record the realised reward. Start at zero pressure,
  not served. The pipe is a trade-off between delivery and the risk of a burst, which uniform
  behaviour rarely gets right.

*Held-out coverage and minimum data* (`scripts/heldout_coverage.py`, exact C*, computed
2026-12-23; G7 after its specification above was committed; no certification method run):

| Family | ε = 0 | 0.25 | 0.5 | 0.75 | 0.9 | 1.0 | Low-coverage datasets |
|---|---|---|---|---|---|---|---|
| G1 | 15.2 | 17.7 | 21.1 | 25.8 | 29.6 | 32.8 | 24,000 |
| G2 | 2.0 | 5.3 | 17.2 | 65.5 | 157.4 | 292.3 | 16,000 |
| G3, median of 50 draws | 4.0 | 4.6 | 5.7 | 7.5 | 8.9 | 10.0 | 3,600 |
| G4, median of 1,000 draws | 2.7 | 2.9 | 3.1 | 3.4 | 3.7 | 4.0 | 0, also with ε = 0.95, 0.99 (leaves H1) |
| G5 | 10.6 | 16.7 | 34.5 | 125.0 | 496.8 | 1,589.3 | 24,000 |
| G6, median of 50 draws | 7.2 | 9.2 | 13.0 | 18.7 | 23.4 | 27.7 | 17,920 |
| G7 | 30.7 | 49.9 | 84.9 | 152.8 | 225.1 | 311.0 | 24,000 |

H1 is therefore decided on m = 6 families (G1, G2, G3, G5, G6, G7) with the thresholds 4 and 3.

### 4.3 Reference policy
π_ref of each MDP is the softmax of Q* at the temperature that puts J(π_ref) halfway between
J(uniform) and J(π*), found by bisection on log(temperature) to within 10⁻¹⁰ of the value gap
(author's choice, §10). Q* is the optimal discounted Q-function and π* its greedy policy with ties
split uniformly (`offcal.coverage`). For G1, where γ = 1, Q* is the optimal Q-function with H
steps to go; every game ends within 9 moves, so it is the optimal Q-function of the game.

## 5. Methods

All methods are run at δ = 0.05 for the primary analysis and at every δ in §2 for calibration
curves. Hyperparameters are fixed on development families with the same number of trial
configurations per method (§7.2) and never tuned on held-out families.

**What every method knows** (`offcal.benchmark`): the state and action sets and valid actions,
γ, H, ρ₀, the behaviour policy, the reward function r(s, a, s') = c(s, a) + u(s') (a per-pair
reward plus an optional reward for entering s'), and the range of one step's reward. The true
kernel P is never given, and neither is the expected reward R(s, a) = c(s, a) + Σ P(s'|s, a) u(s'),
which would reveal information about P. Model-based methods compute expected rewards under their
own kernels; importance-sampling methods use the logged rewards.

**Track A — certify a common candidate.** The candidate π_c is produced by one shared rule: the
optimal stationary policy of the maximum-likelihood MDP estimated from the candidate split, with
unvisited (s, a) pairs given value r_min/(1 − γ), r_min the smallest possible one-step reward (so
they are never chosen when any visited action exists). Each method then bounds Δ on the
certification split.
1. HCOPE / HCPI, Student-t variant on per-trajectory paired differences
   wᵢGᵢ − Gᵢ (importance-weighted candidate return minus observed behaviour return).
2. HCOPE / HCPI, empirical-Bernstein (Maurer–Pontil) variant on the same differences, with the
   clipping level chosen on a fixed 1/20 of the certification split, following Thomas et al. (2015).
3. *Withdrawn in v0.7.* Self-normalised IS bound (Kuzborskij et al., 2021): its guarantee
   assumes a one-step problem with one-hot 0/1 rewards, and its authors leave MDPs open
   (`docs/anchors.md`). The self-normalised estimator is still represented by method 4.
4. Percentile bootstrap of the weighted-IS difference (B = 2,000).
5. Model-based bootstrap (Hanna et al., 2017).
6. Exact Dirichlet-posterior bound: posterior Dirichlet(α₀ + counts) on each P(·|s, a), with
   counts from the **whole** dataset (both splits; `docs/derivations.md`, Corollary 1); M = 1,999
   posterior MDPs, each evaluated exactly; L̂ = the k-th smallest Δ with k = ⌊δ(M + 1)⌋ (k = 100
   at δ = 0.05), which makes the matched-prior guarantee exactly δ for finite M (Proposition 2).
   α₀ = 1 (kept by the author). A posterior computed from the certification split only is an
   ablation.
7. Ensemble LCB: K = 10 tabular Q-estimates fitted on bootstrap resamples, Δ̂ mean minus
   z_{1−δ} × ensemble standard deviation. Two variants: shared bootstrap targets and independent
   targets.
10. *Added in v0.9.* Robust-model bound: worst-case J of π_c minus best-case J of π_b over an L1
   confidence set around the maximum-likelihood kernel, by H-step robust backward induction. The
   radius is √((2/N(s, a)) (log(|S||A| N_max / δ) + |S| log 2)) (Weissman et al., 2003, with a
   union bound over pairs, over the 2^|S| events and over the N_max possible counts), radius 2
   for unvisited pairs. On the event that the true kernel is in the set, which has probability at
   least 1 − δ, the bound holds for every policy at once, so it uses the whole dataset.

**Track B — methods that build their own policy with their own guarantee.**
8. Π_b-SPIBB (Laroche et al., 2019), N∧ fixed on development families (§7.2). Its Theorem 2 gives
   ρ(π, M) ≥ ρ(π_b, M) − ζ with probability 1 − δ, where ρ is the infinite-horizon discounted value
   and ζ = 4V_max/(1 − γ) · √((2/N∧) log(2|S||A|2^|S|/δ)) − ρ(π, M̂) + ρ(π_b, M̂), V_max = R_max/(1 − γ).
   Its bound on the improvement is −ζ. Bootstrapped pairs are those with N(s, a) < N∧, as in the
   paper (its public code uses ≤), and unseen pairs follow the study's self-loop rule. It is scored
   on −ζ against J (the study's target) and against ρ (its own target).
9. *Withdrawn in v0.9.* Robust baseline-regret minimisation (Petrik, Ghavamzadeh & Chow, 2016):
   the problem is NP-hard and the paper's approximate algorithm is defined for a deterministic
   baseline policy, while every baseline in this study is stochastic. Method 10 keeps a
   robust-model method in the study.

**Baseline value.** J(π_b) is not treated as known; every method bounds the difference Δ from
data. (author's choice, §10)

**Data splitting.** Track A uses a 50/50 split: first half for the candidate, second half for
the bound. Track B uses all data, as its guarantee assumes. Reuse of the same data for both is an
ablation (§6).

## 6. Design grid and ablations

* ε (uniform weight in π_b) ∈ {0, 0.25, 0.5, 0.75, 0.9, 1.0}. In v0.3 the grid was
  {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}; the exact table showed C* almost flat for ε ≤ 0.1 (four
  nearly identical cells) and rising steeply towards uniform behaviour, so the grid was moved to
  where coverage changes. Exact C* (`scripts/coverage_table.py`, computed 2026-12-22, before any
  method was run):

  | Family | ε = 0 | 0.25 | 0.5 | 0.75 | 0.9 | 1.0 |
  |---|---|---|---|---|---|---|
  | F2 | 7.2 | 10.0 | 24.3 | 73.5 | 164.6 | 302.9 |
  | F3 | 2.0 | 11.1 | 59.4 | 353.5 | 1,133.7 | 2,609.2 |
  | F1, median of 50 draws | 4.7 | 5.5 | 6.5 | 8.5 | 10.1 | 11.5 |
  | F1, share of draws with C* ≥ 10 | 0.00 | 0.00 | 0.08 | 0.24 | 0.52 | 0.66 |

* n (trajectories) ∈ {50, 200, 1,000, 5,000}
* γ = 0.9, H = 50 for F1–F3 and G2–G7; γ = 1, H = 9 for G1. (author's choice, §10)
* Deterministic rewards in the primary grid.
* R = 1,000 independent datasets per (family, ε, n) cell. The Wilson half-width at a rate of 0.05 is
  then about ±0.014.

Ablations (development families, then repeated once on held-out after v1.0): data reuse vs
splitting; shared vs independent ensemble targets; Dirichlet prior strength α₀ ∈ {0.1, 1, 10} and
prior misspecification (true transitions drawn with concentration 0.1 and 10 while the method
assumes 1); γ ∈ {0.8, 0.95}; Gaussian reward noise with standard deviation 0.1 × reward range.

## 7. Procedure

### 7.1 Timing pilot
One small run (F1 and F3, methods 1, 6 and 7, R = 200, all ε, n ∈ {50, 1,000}) to measure run time
and check the pipeline. Its rates are logged but cannot change any hypothesis or threshold.
Run on 2026-12-26 with every method then implemented (`docs/pilot.md`): 4,800 datasets in about
8 minutes on 4 cores. It found the design problem recorded under v0.6 in the change log; no
threshold or hypothesis direction was changed on the basis of any method's rates.

### 7.2 Hyperparameter protocol
Each method gets the same budget of 8 configurations, evaluated on F1–F3 only. The chosen
configuration is the one with the highest power among configurations whose development BMR
Wilson upper bound is ≤ δ; if none qualifies, the one with the lowest BMR. This rule is fixed
here so it cannot be chosen after seeing held-out results.
Methods 1, 2, 4, 5, 6, 7 and 10 have no free hyperparameter left: their sample sizes (B, M, K),
δ-splits and priors are fixed in §5, so each has one configuration. SPIBB's N∧ is chosen from
{5, 7, 10, 15, 20, 30, 50, 100} (the grid of its paper without 70) on every development cell with
R = 200. Because −ζ is far below zero at these sizes, every N∧ is expected to have power 0, and
the rule above would then not separate them; ties are broken by the rule's counterpart for a
method that builds its own policy: the highest mean true improvement J(π) − J(π_b) among
configurations whose rate of J(π) < J(π_b) has Wilson upper bound ≤ δ, or if none qualifies, the
lowest such rate. This tie-break was written before the search was run.

### 7.3 Randomness
Every dataset is generated from a counter-based seed (method-independent), so all methods see
identical datasets in every cell.

### 7.4 Held-out run
Run once, in full, after the v1.0 tag. Every cell and every method is reported, including
failures and crashes.

## 8. Analysis plan

**Failures.** A method that raises an error, returns a non-finite bound or exceeds 60 s on a
dataset is counted as not certifying. Failures are reported per cell and method. Because that
convention favours a failing method on FIR and BMR, every such table is repeated with failures
counted as false certifications and as misses; a hypothesis whose verdict differs between the two is reported as
inconclusive.

* Per-cell BMR and FIR with Wilson 95% intervals, with Pr(Δ ≤ τ_num); figures of BMR against C*
  and against n, per method.
* H1–H4 are each a single preregistered decision; no further multiplicity correction is applied
  to them. Per-cell statements outside H1–H4 are exploratory and use Bonferroni-adjusted
  intervals within each figure.
* Calibration curves with the BMR = δ diagonal.
* Power and bound tightness per cell.
* Everything is reported for both tracks; Track B is also scored on its own guarantee
  J(π_c) ≥ J(π_b) − ζ.

## 8a. Threats to validity

* **Implementation errors.** Each method passes three anchor checks before it enters the study
  (`docs/anchors.md`): its bound equals the published formula written out independently, it
  agrees with an independent reference implementation where one exists, and its error rate on a
  problem with a known answer matches its guarantee. A published number is also reproduced
  wherever the source specifies its experiment fully; the exact core is tested against rational arithmetic, brute force and
  an independent tic-tac-toe solver; planted-bug (mutation) checks are rerun before the freeze.
* **Candidate rule.** BMR and FIR depend on how the candidate is chosen. The primary candidate rule is
  fixed in §5; a pessimistic candidate rule is run as a secondary, exploratory analysis.
* **Choice of families.** Development and held-out families differ in structure and size, and the
  held-out families are fixed here, before any method runs on them.
* **External validity.** Tabular results need not transfer to function approximation; H4 and the
  linear-MDP step (roadmap step 13) address this.
* **Analytic flexibility.** Every threshold, grid value and decision rule is fixed in this document
  before the held-out run.

## 8b. Deviations

Any change after the v1.0 tag is recorded in a dated "Deviations" section with its reason, and
every result it affects is labelled as deviating from the preregistration.

## 9. Theory

`docs/derivations.md` proves that, when test MDPs are drawn from the prior the posterior uses,
the prior-averaged probability that the posterior bound lies above the true Δ (its BMR) is at most
δ (Proposition 1), and at most ⌊δ(M + 1)⌋ / (M + 1) when the bound is the order statistic of M
exact posterior draws (Proposition 2); FIR is bounded by the same quantity. Neither needs data
splitting. For a fixed MDP there is no guarantee; at most a prior mass η of MDPs can have BMR
above δ / η.

## 10. Author decisions (settled 2026-12-18)

| # | Decision | Choice | Why it matters |
|---|---|---|---|
| 1 | Low-coverage threshold and "over-confident" threshold in H1 | C* ≥ 10, rate > 0.10 (BMR since v0.6, FIR before) | Defines the primary claim |
| 2 | J(π_b) known or estimated | Estimated (bound Δ directly) | Treating it as known hides one source of error and makes results incomparable with HCPI as deployed |
| 3 | Reference policy π_ref | Softmax of Q*, halfway in value | Sets what "behaviour" looks like and drives C* |
| 4 | Horizon and discount | γ = 0.9, H = 50 (γ = 1, H = 9 for tic-tac-toe) | Longer horizons make importance weights explode, which favours model-based methods |
| 5 | Dirichlet prior strength | α₀ = 1 | Sets how informative the Bayesian method is |

## Change log
* 0.1 (2026-12-18): first draft.
* 0.2 (2026-12-20): §9 proved in `docs/derivations.md`; method 6 now uses the finite-sample
  order statistic from Proposition 2. The five defaults in §10 were kept by the author.
* 0.3 (2026-12-20): H1 decided on six held-out families (G5, G6 added; G4 also counts) with a
  symmetric rule around τ = 0.10 and its operating characteristics; Wilson pooling stated;
  minimum low-coverage data per family; method 6 uses M = 1,999 and the whole-data posterior;
  failure handling; threats to validity; deviations policy.
* 0.4 (2026-12-22): exact specifications of F1 to F3 (F3 redesigned so that the far reward is
  optimal); reference-policy details; ε grid moved to where C* varies, with the exact table;
  minimum-data rule rewritten for the direction in which C* grows; random-family protocol
  (50 draws per cell, per-draw C*). All of this uses only method-independent quantities.
* 0.5 (2026-12-23): exact specifications of G1 to G6; G4 uses one draw per dataset in every
  analysis (v0.4 listed it with the 50-draw families, contradicting §4.2); π* for γ = 1 defined
  by the H-step Q-function; H1 thresholds stated for m families. Exact held-out coverage showed
  that G4 can never reach C* ≥ 10 (largest value 5.9 over 1,000 draws: dense transitions and a
  uniform start spread every policy's occupancy), so it leaves H1 under the minimum-data rule
  and serves H2 only. G7 was added so that H1 is again decided on six families; it was fully
  specified in this version before any value or coverage was computed on it. No certification
  method has run on any held-out family.
* 0.6 (2026-12-26): primary metric changed from FIR to the bound-miss rate BMR = Pr(L > Δ), in
  H1 to H4, the hyperparameter protocol and the analysis plan; FIR stays as a secondary metric,
  thresholds unchanged. Reason: in the development pilot (§7.1) the shared candidate improved on
  the behaviour policy in all 4,800 datasets (smallest improvement 8% of the value range), so FIR
  was zero for every method by construction and H1 could not have been supported whatever the
  methods did. That fact depends only on the candidate rule and the families. The pilot's
  method-level miss rates on F1 and F3 were seen before this change; the held-out families have
  still not been used by any method. Also: methods now receive the reward function, not the
  expected-reward table, which leaked information about P in families with entry rewards; the
  candidate's value for untried pairs uses the smallest possible one-step reward. Neither change
  affects F1 or F3.
* 0.7 (2026-12-26): method 3 withdrawn (its guarantee does not cover H-step MDPs). The rule that
  each method reproduce a published number is replaced by three anchor checks, because none of
  the published experiments for methods 1, 2, 4 and 5 is specified fully enough to rerun (sources
  and checks in `docs/anchors.md`). Method 2's clipping level is restricted to c ≥ 1, as in its
  source; on the 4,800 pilot datasets it still certifies none and misses none. The ensemble
  variant that decides H1 is recorded as open.
* 0.8 (2026-12-26): the independent-target ensemble decides H1; the shared-target variant is a
  secondary analysis. The choice was made after the development pilot had been seen, in the
  direction that makes H1 harder to support (reasons in §3).
* 0.9 (2026-12-27): SPIBB specified (§5, method 8), with the bootstrapping rule of the paper and
  its bound −ζ; its gridworld reproduced (`docs/anchors.md`). Method 9 withdrawn and method 10, a
  robust-model bound with exact validity, added (§5). §7.2 states which methods have
  hyperparameters, SPIBB's grid and a tie-break, written before the search was run.
