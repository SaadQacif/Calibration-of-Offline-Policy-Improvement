# Derivations

## 1. Prior-averaged calibration of posterior lower bounds

This is statement 9 of the preregistration. It is the reason hypothesis H2 has a "matched" arm,
and it fixes exactly how the posterior bound must be computed for the guarantee to hold with a
finite number of posterior samples.

### Setting

* θ are the unknown parameters of the MDP (in the study: the transition kernel P; rewards, ρ₀,
  γ and H are known). θ is drawn from a prior Π.
* The behaviour policy π_b is known. Given θ, the dataset D is drawn from p(D | θ): n
  trajectories of π_b.
* A candidate rule c maps the dataset to a policy, π_c = c(D). It may use all of D.
* The improvement is Δ(θ, D) = J_θ(c(D)) − J_θ(π_b), a measurable function of (θ, D), computed
  exactly for any given θ.
* The posterior Π(· | D) is the conditional law of θ given D under the joint law
  Π(dθ) p(D | θ). The π_b factors of the likelihood do not depend on θ, so with a Dirichlet prior
  on each row P(· | s, a) the posterior is Dirichlet(α₀ + N(s, a, ·)), where N are the transition
  counts in D.

A method certifies when its bound L(D) is positive. A **false improvement** is the event
E = {L(D) > 0 and Δ(θ, D) ≤ 0}. The prior-averaged false-improvement rate is
FIR_Π = Pr_{θ ~ Π, D ~ p(·|θ)}(E).

### Proposition 1 (exact posterior quantile)

Let F_D(x) = Π(Δ(θ, D) ≤ x | D) and let L(D) = inf{x : F_D(x) ≥ δ} be the lower δ-quantile of
the posterior law of Δ. Then FIR_Π ≤ δ.

*Proof.* On E we have Δ(θ, D) ≤ 0 < L(D), so E ⊆ {Δ(θ, D) < L(D)}. For every x < L(D),
F_D(x) < δ by definition of the infimum, so
Π(Δ < L(D) | D) = lim_{x ↑ L(D)} F_D(x) ≤ δ.
Because the conditional law of θ given D is the posterior, the tower property gives
Pr(E) ≤ E_D[ Π(Δ < L(D) | D) ] ≤ δ. ∎

### Proposition 2 (finite number of posterior samples)

In practice L(D) is computed from M posterior draws θ₁, …, θ_M ~ Π(· | D), each giving an exact
value Δ_j = Δ(θ_j, D). Let Δ_(1) ≤ … ≤ Δ_(M) be their order statistics, let
k = ⌊δ (M + 1)⌋, and set L̂(D) = Δ_(k) if k ≥ 1 and L̂(D) = −∞ (never certify) if k = 0. Then
FIR_Π ≤ k / (M + 1) ≤ δ, with no Monte Carlo error term.

*Proof.* Conditional on D, the true θ is itself a draw from Π(· | D), independent of the M
posterior draws, so Z₀ = Δ(θ, D), Z₁ = Δ₁, …, Z_M = Δ_M are exchangeable. Break ties with
independent uniforms U₀, …, U_M and rank the pairs (Z_j, U_j) lexicographically; the ranks are
almost surely distinct and, by exchangeability, the rank r₀ of (Z₀, U₀) is uniform on
{1, …, M + 1}. If Z₀ < Δ_(k), fewer than k of Z₁, …, Z_M are ≤ Z₀, so r₀ ≤ k. Hence
Pr(Z₀ < L̂(D) | D) ≤ k / (M + 1). As in Proposition 1, E ⊆ {Z₀ < L̂(D)}, and taking expectations
over D finishes the proof. ∎

With M = 2,000 and δ = 0.05, k = 100 and the bound is 100 / 2,001 ≈ 0.04998.

### Remarks

1. **No data splitting is needed.** The candidate may be chosen on the same data the posterior
   uses; only measurability of c is required. The study still gives this method the same split as
   the other Track A methods so that all methods see the same data, and reports the reuse variant
   as an ablation.
2. **What the guarantee does not say.** It averages over MDPs drawn from the prior. For one fixed
   MDP there is no guarantee. Markov's inequality gives the only general statement: for any
   η ∈ (0, 1], the prior mass of MDPs whose own FIR exceeds δ / η is at most η. For example, at
   most 10% of prior-drawn MDPs can have a FIR above 0.5 when δ = 0.05. H2's misspecification arm
   measures how far this degrades in practice.
3. **It controls the unconditional rate only.** Pr(Δ ≤ 0 | certify) can be much larger than δ when
   certificates are rare. This is why the preregistration reports that share but never tests it
   against δ.
4. **Exactness matters.** Each Δ_j must be the exact improvement under θ_j. Replacing it with an
   estimate (for example fitted Q-values) breaks exchangeability, and the proof no longer applies.
   This is where exact evaluation (`offcal.exact`) is used inside a method, not only for scoring.
5. **Implementation check.** Under the matched prior, Proposition 2 predicts a FIR of at most
   0.04998 at δ = 0.05. A Wilson lower bound above that in the study would mean a bug, and H2
   stops the analysis in that case.

## Change log
* 2026-12-20: Propositions 1 and 2 with proofs.
