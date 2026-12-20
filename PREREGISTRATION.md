# Preregistration: calibration of offline policy-improvement claims

| | |
|---|---|
| Version | **0.2 — DRAFT, not frozen** |
| Date of this draft | 2026-12-20 |
| Author | Saad Qacif |
| Freeze rule | Frozen as v1.0, dated and tagged in git, after (i) the open decisions in §10 are settled and (ii) the timing pilot of §7.1 has run on development families only. Nothing in §4.2 (held-out families) is run through any certification method before the v1.0 tag exists. |

Sections marked **[open]** are decisions that are still the author's call. Each carries the
default that will be used if nothing changes.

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

**Primary metric: false-improvement rate (FIR).** FIR = Pr_D(certify ∧ Δ ≤ τ_num), over the
randomness of the dataset, including the candidate's dependence on D. This is the quantity that a
level-δ guarantee bounds, so FIR ≤ δ is the calibration criterion.

**Secondary metrics.**
* *False-claim share* = Pr(Δ ≤ τ_num | certify), what a practitioner who sees a certificate
  experiences. It can exceed δ even for a calibrated method; it is reported, never tested against δ.
* *Power* = Pr(certify | Δ ≥ 0.1 · V_range).
* *Calibration curve*: FIR against nominal δ ∈ {0.01, 0.05, 0.10, 0.20}.
* *Certification rate* = Pr(certify), unconditional.
* *Bound tightness*: E[Δ − L(D)] over certified datasets.

## 3. Hypotheses and decision rules

Confirmatory tests use the held-out families (§4.2) only. Development families are used to fix
the design and are reported as exploratory. Each hypothesis has three possible outcomes:
**supported**, **rejected** or **inconclusive**. All intervals are Wilson 95% intervals over
independent datasets.

**H1 (primary).** Ensemble lower-confidence-bound certification at δ = 0.05 is over-confident
under low coverage.
*Statistic.* For each held-out family, the FIR pooled over all cells with C* ≥ 10.
*Supported* if, in at least 2 of the 3 held-out families, the point estimate is > 0.10 **and**
the Wilson lower bound is > 0.05. *Rejected* if the Wilson upper bound is ≤ 0.05 in all three.
*Inconclusive* otherwise. **[open: thresholds 10 and 0.10, see §10]**

**H2.** The exact Dirichlet-posterior bound is calibrated when the test MDPs are drawn from its
own prior, and degrades gracefully under misspecification.
*Matched case.* Family G4 (§4.2), whose MDPs are drawn from exactly the prior the method uses.
*Supported* if the prior-averaged FIR has Wilson upper bound ≤ δ (matched) and ≤ 2δ under each
preregistered misspecification (§6), and its power is at least that of the best concentration
bound at the same (n, ε). *Rejected* if the matched-case Wilson lower bound is > δ. Otherwise
inconclusive. (The matched-case claim is also a theorem, see §9; a rejection would indicate an
implementation error, and the analysis would stop until it is found.)

**H3.** Concentration-bound methods (HCOPE / HCPI family) are calibrated but under-powered at
realistic n.
*Supported* if, in every held-out family, their FIR Wilson upper bound is ≤ δ and their power is
< 0.20 at every n ≤ 1,000. *Rejected* if either the FIR Wilson lower bound is > δ in any family,
or the power is ≥ 0.20 at some n ≤ 1,000 in all families. Otherwise inconclusive.

**H4 (transfer, continuous phase).** The ranking of method families by FIR in the tabular study
is preserved on continuous-control datasets (Kendall τ > 0, stratified-bootstrap 95% CI excludes
0). The continuous phase receives its own dated addendum to this document, frozen before any
continuous run; nothing in H4 is final in this draft.

**Exploratory (no decision rule).** Whether FIR is monotone in C* within each method family
(conjecture); whether reusing the candidate-selection data for certification inflates FIR
(selection-bias ablation).

## 4. MDP families

### 4.1 Development families (used to fix the design)
* **F1 random sparse MDPs.** |S| = 20, |A| = 4, each P(·|s, a) supported on 3 random next states
  with Dirichlet(1) weights; rewards R(s, a) ~ U[0, 1]; fresh draw per dataset batch, seeded.
* **F2 gridworld with traps.** 6×6 grid, slip probability 0.1, one goal (+1), three traps (−1),
  absorbing terminals.
* **F3 chain.** 10-state chain with a small reward at the near end and a large reward at the far
  end (hard exploration).

### 4.2 Held-out families (implemented and unit-tested for exact values only, no method runs before v1.0)
* **G1 tic-tac-toe.** The learner plays X against the uniform random opponent; the opponent's
  move is folded into the transition. Exact values are checked against the author's earlier
  enumeration (best reply to the random opponent from the empty board = 0.9948 in that repo's
  reference table), reimplemented here under MIT.
* **G2 river-swim-type MDP** (6 states).
* **G3 random sparse MDPs** as F1, but |S| = 30, |A| = 3, a different generator seed stream, and
  rewards ~ Beta(2, 5).
* **G4 prior-matched MDPs (for H2 only).** |S| = 15, |A| = 3, every P(·|s, a) drawn from a dense
  Dirichlet(α₀ · 1) over all next states, rewards drawn once per MDP and given to every method as
  known, so that transitions are the only unknown. A fresh MDP is drawn for every dataset.

### 4.3 Reference policy
π_ref of each MDP is the softmax of Q* at the temperature that puts J(π_ref) halfway between
J(uniform) and J(π*), found by bisection. **[open]**

## 5. Methods

All methods are run at δ = 0.05 for the primary analysis and at every δ in §2 for calibration
curves. Hyperparameters are fixed on development families with the same number of trial
configurations per method (§7.2) and never tuned on held-out families.

**Track A — certify a common candidate.** The candidate π_c is produced by one shared rule: the
optimal stationary policy of the maximum-likelihood MDP estimated from the candidate split, with
unvisited (s, a) pairs given value R_min/(1 − γ) (so they are never chosen when any visited
action exists). Each method then bounds Δ on the certification split.
1. HCOPE / HCPI, Student-t variant on per-trajectory paired differences
   wᵢGᵢ − Gᵢ (importance-weighted candidate return minus observed behaviour return).
2. HCOPE / HCPI, empirical-Bernstein (Maurer–Pontil) variant on the same differences, with the
   clipping level chosen on a fixed 1/20 of the certification split, following Thomas et al. (2015).
3. Self-normalised IS bound (Kuzborskij et al., 2021).
4. Percentile bootstrap of the weighted-IS difference (B = 2,000).
5. Model-based bootstrap (Hanna et al., 2017).
6. Exact Dirichlet-posterior bound: posterior Dirichlet(α₀ + counts) on each P(·|s, a); M = 2,000
   posterior MDPs, each evaluated exactly; L̂ = the k-th smallest Δ with k = ⌊δ(M + 1)⌋, which
   makes the matched-prior guarantee hold exactly for finite M (`docs/derivations.md`,
   Proposition 2). Default α₀ = 1. **[open]**
7. Ensemble LCB: K = 10 tabular Q-estimates fitted on bootstrap resamples, Δ̂ mean minus
   z_{1−δ} × ensemble standard deviation. Two variants: shared bootstrap targets and independent
   targets.

**Track B — methods that build their own policy with their own guarantee.**
8. SPIBB (Laroche et al., 2019), N∧ fixed on development families.
9. Robust baseline-regret minimisation (Petrik, Ghavamzadeh & Chow, 2016).

**Baseline value.** J(π_b) is not treated as known; every method bounds the difference Δ from
data. **[open]**

**Data splitting.** Track A uses a 50/50 split: first half for the candidate, second half for
the bound. Track B uses all data, as its guarantee assumes. Reuse of the same data for both is an
ablation (§6).

## 6. Design grid and ablations

* ε (uniform weight in π_b) ∈ {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}
* n (trajectories) ∈ {50, 200, 1,000, 5,000}
* γ = 0.9, H = 50 for F1–F3, G2, G3; γ = 1, H = 9 for G1. **[open]**
* Deterministic rewards in the primary grid.
* R = 1,000 independent datasets per (family, ε, n) cell. The Wilson half-width at FIR = 0.05 is
  then about ±0.014.

Ablations (development families, then repeated once on held-out after v1.0): data reuse vs
splitting; shared vs independent ensemble targets; Dirichlet prior strength α₀ ∈ {0.1, 1, 10} and
prior misspecification (true transitions drawn with concentration 0.1 and 10 while the method
assumes 1); γ ∈ {0.8, 0.95}; Gaussian reward noise with standard deviation 0.1 × reward range.

## 7. Procedure

### 7.1 Timing pilot
One small run (F1 and F3, methods 1, 6 and 7, R = 200, all ε, n ∈ {50, 1,000}) to measure run time
and check the pipeline. Its rates are logged but cannot change any hypothesis or threshold.

### 7.2 Hyperparameter protocol
Each method gets the same budget of 8 configurations, evaluated on F1–F3 only. The chosen
configuration is the one with the highest power among configurations whose development FIR
Wilson upper bound is ≤ δ; if none qualifies, the one with the lowest FIR. This rule is fixed
here so it cannot be chosen after seeing held-out results.

### 7.3 Randomness
Every dataset is generated from a counter-based seed (method-independent), so all methods see
identical datasets in every cell.

### 7.4 Held-out run
Run once, in full, after the v1.0 tag. Every cell and every method is reported, including
failures and crashes.

## 8. Analysis plan

* Per-cell FIR with Wilson 95% intervals; figures of FIR against C* and against n, per method.
* H1–H4 are each a single preregistered decision; no further multiplicity correction is applied
  to them. Per-cell statements outside H1–H4 are exploratory and use Bonferroni-adjusted
  intervals within each figure.
* Calibration curves with the δ = FIR diagonal.
* Power and bound tightness per cell.
* Everything is reported for both tracks; Track B is also scored on its own guarantee
  J(π_c) ≥ J(π_b) − ζ.

## 9. Theory

`docs/derivations.md` proves that, when test MDPs are drawn from the prior the posterior uses,
the prior-averaged FIR of the posterior bound is at most δ (Proposition 1), and at most
⌊δ(M + 1)⌋ / (M + 1) when the bound is the order statistic of M exact posterior draws
(Proposition 2). Neither needs data splitting. For a fixed MDP there is no guarantee; at most a
prior mass η of MDPs can have FIR above δ / η.

## 10. Open decisions (author's call)

| # | Decision | Default in this draft | Why it matters |
|---|---|---|---|
| 1 | Low-coverage threshold and "over-confident" threshold in H1 | C* ≥ 10, FIR > 0.10 | Defines the primary claim |
| 2 | J(π_b) known or estimated | Estimated (bound Δ directly) | Treating it as known hides one source of error and makes results incomparable with HCPI as deployed |
| 3 | Reference policy π_ref | Softmax of Q*, halfway in value | Sets what "behaviour" looks like and drives C* |
| 4 | Horizon and discount | γ = 0.9, H = 50 (γ = 1, H = 9 for tic-tac-toe) | Longer horizons make importance weights explode, which favours model-based methods |
| 5 | Dirichlet prior strength | α₀ = 1 | Sets how informative the Bayesian method is |

## Change log
* 0.1 (2026-12-18): first draft.
* 0.2 (2026-12-20): §9 proved in `docs/derivations.md`; method 6 now uses the finite-sample
  order statistic from Proposition 2. The five defaults in §10 were kept by the author.
