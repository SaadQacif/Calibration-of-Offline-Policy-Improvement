# Derivations

## 1. Prior-averaged calibration of posterior lower bounds

This section proves preregistration statement 9. It is the reason hypothesis H2 has a "matched"
arm, and it fixes exactly how the posterior bound must be computed for its guarantee to hold with
a finite number of posterior samples and with a data-dependent candidate.

### 1.1 Setting and assumptions

* **(A1) Parameters.** θ = P, the transition kernel, takes values in Θ = (Δ^{S−1})^{S×A}, a
  product of simplices (a compact, standard Borel space). Rewards, ρ₀, γ and H are known. θ is
  drawn from a prior Π; in the study Π = ⊗_{s,a} Dirichlet(α₀ 1).
* **(A2) Data.** The behaviour policy π_b is known. Given θ, D consists of n i.i.d. H-step
  trajectories of π_b. With deterministic rewards D takes countably many values, so the posterior
  is given by Bayes' formula for every D with positive probability and no measure-theoretic
  subtlety arises. (With reward noise D lives in a standard Borel space and a regular conditional
  distribution of θ given D exists; the arguments below are unchanged.)
* **(A3) Candidate.** π_c = c(D) for a measurable map c. It may use all of D.
* **(A4) Posterior draws.** Given D, θ₁, …, θ_M are i.i.d. from Π(· | D) and conditionally
  independent of the true θ. (They are generated from a separate random stream.)

The improvement is Δ(θ, D) = J_θ(c(D)) − J_θ(π_b), computed exactly for every θ
(`offcal.exact`, or `offcal.posterior.batched_policy_values` for many θ at once).

The likelihood is p(D | θ) = ∏_i ρ₀(s₀ⁱ) ∏_t π_b(a_tⁱ | s_tⁱ) P(s_{t+1}ⁱ | s_tⁱ, a_tⁱ). Only the last
factor depends on θ, so with a product-Dirichlet prior the posterior is
⊗_{s,a} Dirichlet(α₀ 1 + N(s, a, ·)), where N counts the observed transitions in D.

A method certifies when its bound L(D) is positive. A **false improvement** is
E = {L(D) > 0 and Δ(θ, D) ≤ 0}, and the prior-averaged false-improvement rate is
FIR_Π = Pr(E) under the joint law Π(dθ) p(D | θ) (and the law of the posterior draws).

### 1.2 A rank lemma

**Lemma 1.** Let Z₀, Z₁, …, Z_M be exchangeable real random variables, let Z_(1) ≤ … ≤ Z_(M) be
the order statistics of Z₁, …, Z_M, and let 1 ≤ k ≤ M. Then

  Pr(Z₀ < Z_(k)) ≤ k / (M + 1),

with equality when ties among Z₀, …, Z_M have probability zero.

*Proof.* Let U₀, …, U_M be i.i.d. uniform on [0, 1], independent of the Z's. The pairs
(Z_j, U_j) are exchangeable and almost surely distinct in lexicographic order, so the rank r₀ of
(Z₀, U₀) among them is uniform on {1, …, M + 1}. If Z₀ < Z_(k), then fewer than k of Z₁, …, Z_M
satisfy Z_j ≤ Z₀, and every pair ranked below (Z₀, U₀) has Z_j ≤ Z₀; hence r₀ ≤ k and
Pr(Z₀ < Z_(k)) ≤ Pr(r₀ ≤ k) = k / (M + 1). Without ties, r₀ ≤ k implies that at least M − k + 1
of Z₁, …, Z_M exceed Z₀, so Z₀ < Z_(k), and the two events coincide. ∎

### 1.3 Results

**Proposition 1 (exact posterior quantile).** Let F_D(x) = Π(Δ(θ, D) ≤ x | D) and
L(D) = inf{x : F_D(x) ≥ δ}. Then FIR_Π ≤ δ.

*Proof.* On E, Δ(θ, D) ≤ 0 < L(D), so E ⊆ {Δ(θ, D) < L(D)}. For every x < L(D), F_D(x) < δ by
definition of the infimum, so Π(Δ < L(D) | D) = lim_{x ↑ L(D)} F_D(x) ≤ δ. Under (A1)–(A3) the
conditional law of θ given D is Π(· | D), and the tower property gives
Pr(E) ≤ E[Π(Δ < L(D) | D)] ≤ δ. ∎

**Proposition 2 (finite number of posterior draws).** Let Z_j = Δ(θ_j, D) for j = 1, …, M,
k = ⌊δ (M + 1)⌋, and L̂(D) = Z_(k) if k ≥ 1, L̂(D) = −∞ (never certify) if k = 0. Under
(A1)–(A4),

  FIR_Π ≤ Pr(Δ(θ, D) < L̂(D)) ≤ k / (M + 1) ≤ δ,

with no Monte Carlo error term. The middle inequality is an equality when the posterior law of Δ
has no atoms.

*Proof.* Given D, θ and θ₁, …, θ_M are i.i.d. from Π(· | D) by (A1)–(A4), and D is fixed, so
Z₀ = Δ(θ, D), Z₁, …, Z_M are conditionally exchangeable. Lemma 1 gives
Pr(Z₀ < L̂(D) | D) ≤ k / (M + 1), with equality without atoms. E ⊆ {Z₀ < L̂(D)} as in
Proposition 1; take expectations over D. ∎

**Choice of M.** The bound k / (M + 1) equals δ exactly when δ (M + 1) is an integer. The
preregistration therefore uses M = 1,999 at δ = 0.05 (k = 100, bound exactly 0.05).

**Corollary 1 (data splitting).** Suppose D = (D₁, D₂) and the candidate is chosen on D₁ only.
Propositions 1 and 2 hold if the posterior conditions on **all** of D (equivalently, Π(· | D₁) is
the prior for D₂). If the posterior conditions on D₂ alone with the original prior Π, the law of
θ given D is Π(· | D₁, D₂) ≠ Π(· | D₂), Z₀ is no longer exchangeable with the posterior draws,
and the proof does not apply. In the direction that matters in practice, a candidate chosen to
look good on D₁, dropping D₁ tends to make the bound conservative rather than over-confident: in
the setting of §1.5 with n = 8 split 4/4 (8,000 replicates), Pr(Z₀ < L̂) was 0.103 with the full
posterior and 0.026 with the D₂-only posterior, against 0.1. Using all of D is therefore both
covered by the proof and more powerful.

### 1.4 Remarks

1. **No data splitting is needed.** The candidate may be chosen on the same data the posterior
   uses; only measurability of c is required.
2. **Sharpness.** If L(D) > 0 then F_D(0) < δ, so FIR_Π = E[F_D(0) 1{L(D) > 0}] < δ. The bound δ
   cannot be improved in general: priors that put F_D(0) just below δ on most datasets push FIR_Π
   arbitrarily close to δ.
3. **What the guarantee does not say.** It averages over MDPs drawn from the prior. For one fixed
   MDP there is no guarantee. Markov's inequality gives the only general statement: for any
   η ∈ (0, 1], the prior mass of MDPs whose own FIR exceeds δ / η is at most η (at δ = 0.05, at most
   10% of prior-drawn MDPs can have a FIR above 0.5). H2's misspecification arm measures how far
   this degrades in practice.
4. **It controls the unconditional rate only.** Pr(Δ ≤ 0 | certify) can be much larger than δ when
   certificates are rare, which is why the preregistration reports that share but never tests it
   against δ.
5. **Exactness matters.** Each Z_j must be the exact improvement under θ_j. Replacing it with an
   estimate (for example fitted Q-values) breaks exchangeability.

### 1.5 Numerical check

`tests/test_posterior.py::test_proposition_2_holds_by_simulation` draws MDPs from the Dirichlet(1)
prior (S = 3, A = 2, H = 3, γ = 0.9, reward 1 for being in state 1, uniform behaviour, n = 4
trajectories, candidate chosen on all data, M = 39, δ = 0.1, so k / (M + 1) = 0.1). Over 6,000
replicates it checks Lemma 1 two-sided (Pr(Z₀ < L̂) within 4 standard errors of 0.1, since there
are no atoms here), checks FIR ≤ 0.1, and checks that between 10% and 90% of datasets are
certified, so the test cannot pass by never certifying. A separate run with 20,000 replicates gave
Pr(Z₀ < L̂) = 0.099, FIR = 0.017 and a certification rate of 0.26.

## Change log
* 2026-12-20: Propositions 1 and 2 with proofs.
* 2026-12-20: assumptions stated; rank lemma with ties and equality case; Corollary 1 (the
  the posterior should condition on the candidate split too); sharpness remark; choice M = 1,999;
  numerical check.
