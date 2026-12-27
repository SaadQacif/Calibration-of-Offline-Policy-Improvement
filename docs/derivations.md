# Derivations

## 1. Prior-averaged calibration of posterior lower bounds

This section proves preregistration statement 9. It is the reason hypothesis H2 has a "matched"
arm, and it fixes exactly how the posterior bound must be computed for its guarantee to hold with
a finite number of posterior samples and with a data-dependent candidate.

### 1.1 Setting and assumptions

Four assumptions are used throughout.

**(A1) Parameters.** The unknown parameter is the transition kernel $`\theta = P`$, which takes
values in the product of simplices $`\Theta = (\Delta^{S-1})^{S \times A}`$, a compact standard
Borel space. Rewards, $`\rho_0`$, $`\gamma`$ and $`H`$ are known. The parameter is drawn from a
prior $`\Pi`$; in the study $`\Pi = \bigotimes_{s,a} \mathrm{Dirichlet}(\alpha_0 \mathbf{1})`$.

**(A2) Data.** The behaviour policy $`\pi_b`$ is known. Given $`\theta`$, the dataset $`D`$ consists
of $`n`$ independent $`H`$-step trajectories of $`\pi_b`$. With deterministic rewards $`D`$ takes
countably many values, so the posterior is given by Bayes' formula for every $`D`$ with positive
probability and no measure-theoretic subtlety arises. With reward noise $`D`$ lives in a standard
Borel space, a regular conditional distribution of $`\theta`$ given $`D`$ exists, and the arguments
below are unchanged.

**(A3) Candidate.** The candidate is $`\pi_c = c(D)`$ for a measurable map $`c`$. It may use all
of $`D`$.

**(A4) Posterior draws.** Given $`D`$, the draws $`\theta_1, \dots, \theta_M`$ are independent
with law $`\Pi(\cdot \mid D)`$ and conditionally independent of the true $`\theta`$. They are
generated from a separate random stream.

The improvement is $`\Delta(\theta, D) = J_\theta(c(D)) - J_\theta(\pi_b)`$, computed exactly for
every $`\theta`$ (`offcal.exact`, or `offcal.posterior.batched_policy_values` for many values of
$`\theta`$ at once). The likelihood is

```math
p(D \mid \theta) = \prod_{i=1}^{n} \rho_0(s_0^i) \prod_{t} \pi_b(a_t^i \mid s_t^i)\, P(s_{t+1}^i \mid s_t^i, a_t^i).
```

Only the last factor depends on $`\theta`$, so with a product-Dirichlet prior the posterior is
$`\bigotimes_{s,a} \mathrm{Dirichlet}(\alpha_0 \mathbf{1} + N(s, a, \cdot))`$, where $`N`$ counts
the observed transitions in $`D`$.

A method certifies when its bound $`L(D)`$ is positive. A false improvement is the event
$`E = \{L(D) > 0 \text{ and } \Delta(\theta, D) \le 0\}`$, and the prior-averaged
false-improvement rate is $`\mathrm{FIR}_\Pi = \Pr(E)`$ under the joint law
$`\Pi(d\theta)\, p(D \mid \theta)`$ and the law of the posterior draws.

### 1.2 A rank lemma

**Lemma 1.** Let $`Z_0, Z_1, \dots, Z_M`$ be exchangeable real random variables, let
$`Z_{(1)} \le \dots \le Z_{(M)}`$ be the order statistics of $`Z_1, \dots, Z_M`$, and let
$`1 \le k \le M`$. Then

```math
\Pr\bigl(Z_0 < Z_{(k)}\bigr) \le \frac{k}{M + 1},
```

with equality when ties among $`Z_0, \dots, Z_M`$ have probability zero.

*Proof.* Let $`U_0, \dots, U_M`$ be independent and uniform on $`[0, 1]`$, independent of the
$`Z_j`$. The pairs $`(Z_j, U_j)`$ are exchangeable and almost surely distinct in lexicographic
order, so the rank $`r_0`$ of $`(Z_0, U_0)`$ among them is uniform on $`\{1, \dots, M + 1\}`$. If
$`Z_0 < Z_{(k)}`$, then fewer than $`k`$ of $`Z_1, \dots, Z_M`$ satisfy $`Z_j \le Z_0`$, and every
pair ranked below $`(Z_0, U_0)`$ has $`Z_j \le Z_0`$; hence $`r_0 \le k`$ and
$`\Pr(Z_0 < Z_{(k)}) \le \Pr(r_0 \le k) = k / (M + 1)`$. Without ties, $`r_0 \le k`$ implies that at
least $`M - k + 1`$ of $`Z_1, \dots, Z_M`$ exceed $`Z_0`$, so $`Z_0 < Z_{(k)}`$ and the two events
coincide. $`\blacksquare`$

### 1.3 Results

**Proposition 1 (exact posterior quantile).** Let $`F_D(x) = \Pi(\Delta(\theta, D) \le x \mid D)`$
and $`L(D) = \inf\{x : F_D(x) \ge \delta\}`$. Then $`\mathrm{FIR}_\Pi \le \delta`$.

*Proof.* On $`E`$ we have $`\Delta(\theta, D) \le 0 < L(D)`$, so
$`E \subseteq \{\Delta(\theta, D) < L(D)\}`$. For every $`x < L(D)`$, $`F_D(x) < \delta`$ by
definition of the infimum, so
$`\Pi(\Delta < L(D) \mid D) = \lim_{x \uparrow L(D)} F_D(x) \le \delta`$. Under (A1) to (A3) the
conditional law of $`\theta`$ given $`D`$ is $`\Pi(\cdot \mid D)`$, and the tower property gives
$`\Pr(E) \le \mathbb{E}[\Pi(\Delta < L(D) \mid D)] \le \delta`$. $`\blacksquare`$

**Proposition 2 (finite number of posterior draws).** Let $`Z_j = \Delta(\theta_j, D)`$ for
$`j = 1, \dots, M`$, let $`k = \lfloor \delta (M + 1) \rfloor`$, and let $`\hat L(D) = Z_{(k)}`$ if
$`k \ge 1`$ and $`\hat L(D) = -\infty`$ (never certify) if $`k = 0`$. Under (A1) to (A4),

```math
\mathrm{FIR}_\Pi \le \Pr\bigl(\Delta(\theta, D) < \hat L(D)\bigr) \le \frac{k}{M + 1} \le \delta,
```

with no Monte Carlo error term. The middle inequality is an equality when the posterior law of
$`\Delta`$ has no atoms.

*Proof.* Given $`D`$, the true $`\theta`$ and the draws $`\theta_1, \dots, \theta_M`$ are
independent with law $`\Pi(\cdot \mid D)`$ by (A1) to (A4), and $`D`$ is fixed, so
$`Z_0 = \Delta(\theta, D), Z_1, \dots, Z_M`$ are conditionally exchangeable. Lemma 1 gives
$`\Pr(Z_0 < \hat L(D) \mid D) \le k / (M + 1)`$, with equality without atoms. As in Proposition 1,
$`E \subseteq \{Z_0 < \hat L(D)\}`$; take expectations over $`D`$. $`\blacksquare`$

**Choice of $`M`$.** The bound $`k / (M + 1)`$ equals $`\delta`$ exactly when $`\delta (M + 1)`$ is
an integer. The preregistration therefore uses $`M = 1{,}999`$ at $`\delta = 0.05`$, which gives
$`k = 100`$ and a bound of exactly $`0.05`$.

**Corollary 1 (data splitting).** Suppose $`D = (D_1, D_2)`$ and the candidate is chosen on
$`D_1`$ only. Propositions 1 and 2 hold if the posterior conditions on all of $`D`$, which is the
same as using $`\Pi(\cdot \mid D_1)`$ as the prior for $`D_2`$. If the posterior conditions on
$`D_2`$ alone with the original prior $`\Pi`$, the law of $`\theta`$ given $`D`$ is
$`\Pi(\cdot \mid D_1, D_2) \ne \Pi(\cdot \mid D_2)`$, so $`Z_0`$ is no longer exchangeable with the
posterior draws and the proof does not apply. In the direction that matters in practice, a
candidate chosen to look good on $`D_1`$, dropping $`D_1`$ tends to make the bound conservative
rather than over-confident: in the setting of §1.5 with $`n = 8`$ split 4 and 4 (8,000
replicates), $`\Pr(Z_0 < \hat L)`$ was 0.103 with the full posterior and 0.026 with the
$`D_2`$-only posterior, against 0.1. Using all of $`D`$ is therefore both covered by the proof and
more powerful.

### 1.4 Remarks

No data splitting is needed: the candidate may be chosen on the same data the posterior uses, and
only measurability of $`c`$ is required.

The bound is sharp. If $`L(D) > 0`$ then $`F_D(0) < \delta`$, so
$`\mathrm{FIR}_\Pi = \mathbb{E}[F_D(0)\, \mathbf{1}\{L(D) > 0\}] < \delta`$. The value $`\delta`$
cannot be improved in general, because priors that put $`F_D(0)`$ just below $`\delta`$ on most
datasets push $`\mathrm{FIR}_\Pi`$ arbitrarily close to $`\delta`$.

The guarantee averages over MDPs drawn from the prior; for one fixed MDP there is none. Markov's
inequality gives the only general statement: for any $`\eta \in (0, 1]`$, the prior mass of MDPs
whose own false-improvement rate exceeds $`\delta / \eta`$ is at most $`\eta`$. At
$`\delta = 0.05`$, at most 10% of prior-drawn MDPs can have a rate above 0.5. The
misspecification arm of H2 measures how far this degrades in practice.

The guarantee controls the unconditional rate only. The conditional probability
$`\Pr(\Delta \le 0 \mid \text{certify})`$ can be much larger than $`\delta`$ when certificates are
rare, which is why the preregistration reports that share but never tests it against
$`\delta`$.

Exactness matters. Each $`Z_j`$ must be the exact improvement under $`\theta_j`$; replacing it
with an estimate, such as fitted Q-values, breaks exchangeability.

### 1.5 Numerical check

`tests/test_posterior.py::test_proposition_2_holds_by_simulation` draws MDPs from the
$`\mathrm{Dirichlet}(1)`$ prior with $`S = 3`$, $`A = 2`$, $`H = 3`$, $`\gamma = 0.9`$, reward 1 for
being in state 1, uniform behaviour, $`n = 4`$ trajectories, the candidate chosen on all data,
$`M = 39`$ and $`\delta = 0.1`$, so that $`k / (M + 1) = 0.1`$. Over 6,000 replicates it checks
Lemma 1 two-sided ($`\Pr(Z_0 < \hat L)`$ within 4 standard errors of 0.1, since there are no atoms
here), checks that the false-improvement rate is at most 0.1, and checks that between 10% and 90%
of datasets are certified, so the test cannot pass by never certifying. A separate run with 20,000
replicates gave $`\Pr(Z_0 < \hat L) = 0.099`$, a false-improvement rate of 0.017 and a
certification rate of 0.26.

`tests/test_certifiers.py::test_proposition_2_at_study_settings_through_the_certifier` repeats the
check at the study's settings, $`M = 1{,}999`$ and $`\delta = 0.05`$, end to end through the
certifier interface, with the candidate chosen on the first half of the data and the posterior on
all of it, on MDPs with $`S = 4`$, $`A = 2`$ and $`H = 8`$ drawn from the method's own prior and
$`n = 12`$ trajectories. Over 3,000 datasets the miss rate $`\Pr(\Delta < \hat L)`$ was 0.045,
against an exact 0.05, within 1.2 standard errors.

## Change log

On 2026-12-20, Propositions 1 and 2 were written with proofs. Later the same day the assumptions
were stated, the rank lemma gained its treatment of ties and its equality case, and Corollary 1
(the posterior must condition on the candidate split too), the sharpness remark, the choice
$`M = 1{,}999`$ and the numerical check were added. On 2026-12-27 the check at the study's
settings was added and the document was set in GitHub's mathematics syntax.
