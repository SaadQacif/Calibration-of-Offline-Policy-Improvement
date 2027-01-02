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

**(A2) Data.** The behaviour policy $`\pi_b`$ is known and is chosen independently of
$`\theta`$: it is a fixed policy, or a function of design variables (such as $`\varepsilon`$ and a
seed) that are independent of $`\theta`$ under the prior. Given $`\theta`$ and $`\pi_b`$, the
dataset $`D`$ consists of $`n`$ independent $`H`$-step trajectories of $`\pi_b`$. With deterministic rewards $`D`$ takes
countably many values, so the posterior is given by Bayes' formula for every $`D`$ with positive
probability and no measure-theoretic subtlety arises. With reward noise $`D`$ lives in a standard
Borel space, a regular conditional distribution of $`\theta`$ given $`D`$ exists, and the arguments
below are unchanged.

**(A3) Candidate.** The candidate is $`\pi_c = c(D)`$ for a measurable map $`c`$. It may use all
of $`D`$.

The independence in (A2) is what makes the transition counts sufficient. The likelihood of $`D`$
is $`\prod_t \pi_b(a_t \mid s_t) \prod_t \theta(s_{t+1} \mid s_t, a_t)`$ times factors that do not
involve $`\theta`$. If $`\pi_b`$ does not depend on $`\theta`$, the first product is a constant and
the posterior is the product of Dirichlet posteriors of the counts, which is what method 6 draws
from. If $`\pi_b`$ were built from $`\theta`$, for instance as a softmax of $`\theta`$'s optimal
Q-function, the logged actions, and $`\pi_b`$ itself, would carry information about $`\theta`$, the
correct posterior would be $`\Pi(\cdot \mid D, \pi_b)`$, and the Dirichlet posterior of the counts
would not be it, so Propositions 1 and 2 would not apply to it. In the development families and
in G1 to G3 and G5 to G7 the behaviour policy is built from the MDP's own optimal values (§4.3 of
the preregistration); there the MDP is fixed rather than drawn from the method's prior, no
Bayesian guarantee is claimed, and the posterior method is scored empirically like every other
method. In G4, where the guarantee is tested, the reference policy is drawn independently of the
transitions (preregistration §4.2, v0.18).

The random quantities, and what each statement conditions on, are therefore: $`\theta \sim \Pi`$;
the design ($`\varepsilon`$, $`n`$ and the seeds that fix $`\pi_b`$), independent of $`\theta`$;
$`D`$ given $`\theta`$ and $`\pi_b`$; the candidate $`c(D)`$, a function of $`D`$ and of a candidate
split drawn independently of $`\theta`$ (Corollary 1); and the posterior draws given $`D`$, from a
separate stream. Propositions 1 and 2 average over $`\theta`$ and $`D`$ given the design; they are
statements about the prior-averaged miss rate, not about coverage for a fixed $`\theta`$.

**(A4) Posterior draws.** Given $`D`$, the draws $`\theta_1, \dots, \theta_M`$ are independent
with law $`\Pi(\cdot \mid D)`$ and conditionally independent of the true $`\theta`$. They are
generated from a separate random stream.

The improvement is $`\Delta(\theta, D) = J_\theta(c(D)) - J_\theta(\pi_b)`$, computed by backward
induction, without sampling, for every $`\theta`$ (`offcal.exact`, or `offcal.posterior.batched_policy_values` for many values of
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

### 1.6 The horizon, the conditions for equality and randomised candidates

**Two objectives.** The study's target is the finite-horizon discounted value

```math
J_H(\pi) = \mathbb{E}_\pi\Bigl[\sum_{t=0}^{H-1} \gamma^t R_t\Bigr],
```

with $`H = 50`$ and $`\gamma = 0.9`$ in every confirmatory family, computed by $`H`$ steps of
backward induction. Every $`\Delta`$ in this document and every miss in the study is defined with
$`J_H`$, and every trajectory in the data has exactly $`H`$ steps, so the estimators and the truth
target the same quantity. The infinite-horizon value
$`J_\infty(\pi) = \mathbb{E}_\pi[\sum_{t=0}^{\infty} \gamma^t R_t]`$ enters in one place only: the
reference policy $`\pi^*`$ that defines the coverage $`C^*`$ (and, through the softmax of the same
$`Q^*`$, the reference policy of the families other than G4) is the greedy policy of the
infinite-horizon discounted $`Q^*`$ when $`\gamma < 1`$ (`coverage.optimal_q`). It is a fixed,
stationary comparator for coverage and is not, in general, the stationary maximiser of $`J_H`$.
`tests/test_posthoc_theory.py::test_reference_policy_differs_from_the_finite_horizon_optimum`
records a two-state example at the study's own horizon and discount: state 0 pays 0.8999 and
stays under one action, and pays 0 and moves to an absorbing state paying 1 under the other. With
$`\gamma = 0.9`$ the discounted values are 8.999 for staying and 9.000 for moving, so $`\pi^*`$
moves, while over $`H = 50`$ steps staying is better: $`J_{50}`$ is 8.9526 for staying and 8.9485
for moving. A second test with a reward of 0.6 shows the same disagreement at $`H = 2`$ and the
agreement that returns once the stay reward is far from the threshold. The shared candidate is also built from the infinite-horizon
discounted values of the fitted model. Neither choice affects any guarantee: Propositions 1 to 6
hold for any measurable candidate, and $`C^*`$ is a method-independent description of the data,
not part of any method.

**When equality holds.** Proposition 2 gives $`\Pr(\Delta < \hat L) \le k/(M+1)`$ under (A1) to
(A4) and $`k = \lfloor \delta(M+1) \rfloor \ge 1`$. The exact value is as follows.

**Proposition 7 (exact miss rate).** Under (A1) to (A4), with a product of Dirichlet posteriors with
positive parameters and $`\hat L`$ as in Proposition 2, let $`q = \Pr\bigl(\theta \mapsto \Delta(\theta, D)\ \text{is
constant on}\ \Theta\bigr)`$. Then

```math
\Pr\bigl(\Delta(\theta, D) < \hat L(D)\bigr) = \frac{k}{M + 1}\,(1 - q).
```

*Proof.* If $`k = 0`$, $`\hat L = -\infty`$ never exceeds the truth and both sides are zero.
Let $`k \ge 1`$ and condition on $`D`$. If $`\Delta(\cdot, D)`$ is not constant, its posterior law is atomless
by Proposition 6 and Lemma 1 gives the conditional miss probability $`k/(M+1)`$ exactly. If it is
constant, every $`Z_j`$ equals $`Z_0`$, so $`\hat L = Z_0`$ and the strict miss $`Z_0 < \hat L`$
cannot occur. Averaging over $`D`$ gives the result. $`\blacksquare`$

The matched arm therefore has miss rate exactly $`0.05`$ if and only if $`q = 0`$. Whether $`q = 0`$
depends on the behaviour policy and on the candidate rule, including its numerical tie rule.

**Proposition 7a (when the improvement can be constant).** Let $`S \ge 2`$, $`A \ge 2`$,
$`H \ge 2`$, $`\gamma > 0`$ (so that $`c_H = \sum_{t<H} \gamma^t > 1`$), $`\rho_0`$ uniform, rewards $`R \in [0,1]^{S \times A}`$ with a density, a behaviour policy
$`\pi_b = (1-\varepsilon)\pi_{\mathrm{ref}} + \varepsilon\,\mathrm{uniform}`$ with each
$`\pi_{\mathrm{ref}}(\cdot \mid s)`$ drawn from a law with a density on the open simplex,
independently of $`R`$, and a candidate $`\pi_c = c(D)`$ taking values in a finite set
$`\mathcal{C}`$ of policies that does not depend on $`R`$ or $`\pi_b`$. (The study's candidate rule,
a greedy policy that splits ties, including near-ties within a relative tolerance of
$`10^{-9}`$, uniformly over the tied actions, takes values in the finite set of policies that are
uniform on a non-empty subset of actions in each state; the tolerance decides which element is
chosen, not the set.)

(a) If $`\varepsilon < 1`$, then $`q = 0`$.

(b) If $`\varepsilon = 1`$, so that $`\pi_b`$ is uniform, then up to a null event
$`\Delta(\cdot, D)`$ is constant exactly when the candidate is uniform in every state, in which case
$`\Delta(\cdot, D) \equiv 0`$; hence $`q = \Pr(\pi_c(\cdot \mid s) = \mathrm{uniform}\ \text{for
all}\ s)`$, which need not be zero.

*Proof.* Write $`g_\pi(s) = \sum_a (\pi - \pi_b)(a \mid s) R(s, a)`$; the assumptions
$`H \ge 2`$ and $`\gamma > 0`$ give $`c_H > 1`$, which the comparison below uses. $`\Delta(\cdot, D)`$ is a polynomial, hence continuous, on the
closed set $`\Theta`$, so if it is constant it takes the same value at the vertex kernels below.
Under the kernel $`\theta^{\circ}`$ in which every state loops to itself,
$`\Delta(\theta^{\circ}, D) = c_H\, \rho_0^\top g_{\pi_c}`$; under the kernel $`\theta^{s^*}`$ in
which every pair moves to $`s^*`$, $`\Delta(\theta^{s^*}, D) = \rho_0^\top g_{\pi_c} +
(c_H - 1)\, g_{\pi_c}(s^*)`$. Equality for every $`s^*`$, with $`\rho_0`$ uniform, forces
$`g_{\pi_c}(s) = g_{\pi_c}(s')`$ for all $`s, s'`$. The constancy event is therefore contained in
$`B = \bigcup_{\pi \in \mathcal{C}} B_\pi`$ with $`B_\pi = \bigcap_{s, s'}
\{g_\pi(s) = g_\pi(s')\}`$, and $`\mathcal{C}`$ is finite and fixed in advance. For
$`s \ne s'`$, given $`\pi_b`$, $`g_\pi(s) - g_\pi(s')`$ is a linear form in $`R(s, \cdot)`$ and
$`R(s', \cdot)`$ with coefficient vectors $`(\pi - \pi_b)(\cdot \mid s)`$ and
$`-(\pi - \pi_b)(\cdot \mid s')`$; where it is not the zero form, its zero set is null under the
density of $`R`$, which is independent of $`\pi_b`$.

(a) If $`\varepsilon < 1`$, $`\pi_b(\cdot \mid s)`$ has a density on a subset of the open simplex,
so $`\pi_b(\cdot \mid s) = \pi(\cdot \mid s)`$ has probability zero for each of the finitely many
$`\pi \in \mathcal{C}`$, the form is non-zero for every pair of states almost surely, and
$`\Pr(B) = 0`$.

(b) If $`\varepsilon = 1`$, the form for $`(s, s')`$ is the zero form exactly when
$`\pi(\cdot \mid s) = \pi(\cdot \mid s') = \mathrm{uniform}`$. If $`\pi`$ is not uniform in some
state $`s_1`$, the form for $`(s_1, s')`$ with any $`s' \ne s_1`$ is non-zero and $`B_\pi`$ is
null. So, up to a null event, constancy implies that $`\pi_c`$ is uniform in every state.
Conversely, if $`\pi_c = \pi_b`$ then $`\Delta(\cdot, D) \equiv 0`$. $`\blacksquare`$

**Consequence for G4.** G4 meets the conditions: 15 states, 3 actions, uniform $`\rho_0`$, rewards
uniform on $`[0,1]`$, $`\pi_{\mathrm{ref}}(\cdot \mid s) \sim \mathrm{Dirichlet}(1,1,1)`$ from a
separate stream, and the candidate rule above. By (a), the five cells with $`\varepsilon < 1`$
have $`q = 0`$ and miss rate exactly $`0.05`$. In the cell with $`\varepsilon = 1`$, (b) makes a
constant improvement possible, and then the improvement is exactly zero. None of the 4,000
recorded datasets of that cell in G4, G4c0.1 or G4c10 has a zero improvement: the smallest
$`|\Delta|`$ there is 0.35 of the value range. This is an estimate, not part of the theorem: the
formula $`0.05(1 - q)`$ is exact, while $`q`$ itself is unknown. Observing no constant improvement
among 4,000 datasets gives the cell's $`q`$ a 95% Clopper-Pearson upper confidence bound of
$`0.00092`$, hence the arm's $`q`$ an upper confidence bound of $`0.00092/6 \approx 0.00015`$, and
at that confidence the arm's exact miss rate lies in $`[0.049992, 0.05]`$, a difference that no
sample of 24,000 datasets can detect. Proposition 2's inequality holds in every case; only the claim of exact
equality needs $`q = 0`$. The closed forms in the proof are checked against exact evaluation, and
the boundary case, in which the improvement vanishes for every kernel and the posterior bound
cannot miss, is checked directly, in `tests/test_posthoc_theory.py`. In floating point, ties could
also arise by rounding; the check cited under Proposition 6 found none among 1,999 draws.

**Randomised candidates.** If the candidate is $`c(D, U)`$ with $`U`$ independent of
$`\theta`$, of the posterior draws and of $`D`$, condition on $`(D, U)`$ instead of $`D`$: the
true $`\theta`$ and the draws remain conditionally independent with law $`\Pi(\cdot \mid D)`$,
because $`U`$ carries no information about $`\theta`$, so Lemma 1 applies as before and
Propositions 1, 2 and 6 hold unchanged. What is excluded is a candidate that depends on the true
$`\theta`$ or on the posterior draws used for the bound.

## 2. Selection bias: a valid bound applied to a candidate chosen on the same data

This section is theory step T1 of the roadmap. It explains why Track A certifies on a split the
candidate never saw (preregistration §5), why the two methods allowed to use the whole dataset are
exactly those whose guarantee holds for every policy at once, and what the data-reuse ablation of
§6 is expected to find.

### 2.1 Setting

Let $`\pi_1, \dots, \pi_K`$ be a finite set of candidate policies fixed before the data are seen,
with true improvements $`\Delta_k = J(\pi_k) - J(\pi_b)`$. For each $`k`$ a method returns a lower
bound $`L_k(D)`$ that is valid pointwise: its excess $`E_k = L_k(D) - \Delta_k`$ satisfies

```math
q_k(t) = \Pr(E_k > t), \qquad q_k(0) \le \delta .
```

A selection rule $`\hat k(D)`$ picks one candidate from the same data, and the method reports
$`L_{\hat k}`$. The selected bound misses on the event $`\mathcal{E} = \{L_{\hat k} > \Delta_{\hat k}\}`$.
Write $`s = \max_k \Delta_k - \min_k \Delta_k`$ for the spread of the true improvements over the
candidate set.

### 2.2 Result

**Proposition 3 (selection on the same data).**

(a) For every selection rule, $`\Pr(\mathcal{E}) \le \Pr(\bigcup_k \{E_k > 0\}) \le \sum_k q_k(0) \le K\delta`$.

(b) If the rule certifies the candidate with the largest bound, $`\hat k \in \arg\max_k L_k`$ with
any tie-breaking, then $`\Pr(\mathcal{E}) \ge \Pr(\max_k E_k > s)`$, and if the excesses
$`E_1, \dots, E_K`$ are independent,

```math
\Pr(\mathcal{E}) \ge 1 - \prod_{k=1}^{K} \bigl(1 - q_k(s)\bigr).
```

(c) If moreover all candidates have the same improvement ($`s = 0`$), then
$`\mathcal{E} = \bigcup_k \{E_k > 0\}`$ exactly, and with independent excesses

```math
\Pr(\mathcal{E}) = 1 - \prod_{k=1}^{K} \bigl(1 - q_k(0)\bigr),
```

which equals $`1 - (1 - \delta)^K`$ when every bound has level exactly $`\delta`$.

*Proof.* (a) On $`\mathcal{E}`$ the excess of the selected candidate is positive, so some $`E_k`$
is positive; the second inequality is the union bound. (b) Let $`\Delta_{\max}`$ and
$`\Delta_{\min}`$ be the largest and smallest improvements. For every $`j`$,
$`L_j - \Delta_j \le L_j - \Delta_{\min} \le \max_k L_k - \Delta_{\min}`$, so
$`\max_j E_j - s \le \max_k L_k - \Delta_{\max}`$. Since $`L_{\hat k} = \max_k L_k`$ and
$`\Delta_{\hat k} \le \Delta_{\max}`$,

```math
L_{\hat k} - \Delta_{\hat k} \ge \max_k L_k - \Delta_{\max} \ge \max_j E_j - s ,
```

so $`\{\max_j E_j > s\} \subseteq \mathcal{E}`$. With independent excesses,
$`\Pr(\max_j E_j > s) = 1 - \prod_j (1 - q_j(s))`$. (c) With $`s = 0`$, (b) gives
$`\bigcup_k \{E_k > 0\} \subseteq \mathcal{E}`$ and (a) gives the reverse inclusion. $`\blacksquare`$

**Corollary 3 (splitting restores the level).** If $`\hat k`$ depends only on a part $`D_1`$ of the
data and each $`L_k`$ is computed on a part $`D_2`$ independent of $`D_1`$, then
$`\Pr(\mathcal{E}) = \mathbb{E}\bigl[q_{\hat k}(0)\bigr] \le \delta`$, because conditionally on
$`D_1`$ the selected bound is a fixed candidate's bound on fresh data.

### 2.3 What it means for the study

The union bound in (a) is the right order and cannot be improved in general: by (c), $`K`$
exchangeable candidates whose bounds have level exactly $`0.05`$ give a selected miss rate of
$`1 - 0.95^K`$, which is 0.0975 for two candidates, 0.226 for five, 0.401 for ten and 0.642 for
twenty. By (b), what matters is not the total number of candidates but the number whose improvement
lies within the spread $`s`$ of the best one, each contributing its probability $`q_k(s)`$ of
overshooting by more than $`s`$: many near-optimal candidates make the selected bound fail often,
while candidates far below the best barely count. This is the lower bound that roadmap step T1
asked for.

The study's candidate rule is the maximum-likelihood optimum, not the largest bound, so
Proposition 3(b) does not apply to it directly; (a) does, and so does Corollary 3. Track A
therefore chooses the candidate on one half of the data and certifies it on the other half, which
by Corollary 3 keeps every pointwise-valid method at its nominal level whatever the candidate rule.
Methods 6 and 10 may use the whole dataset for a different reason: the posterior guarantee of §1
holds for a measurable data-dependent candidate (Proposition 2), and the robust-model bound holds
for every policy at once on its confidence event, so neither relies on pointwise validity. The
data-reuse ablation of preregistration §6 measures how far the other methods drift when the split
is dropped; Proposition 3 says the drift is bounded by the number of candidates the rule can
effectively choose between, and is largest in cells where many policies are nearly as good as the
best.

### 2.4 Exact check

`tests/test_selection.py` checks Proposition 3 and Corollary 3 by enumerating every dataset of a
one-step tabular MDP ($`H = 1`$) with $`K`$ actions whose rewards are Bernoulli, each action tried
$`n`$ times, a known baseline value, and the one-sided Clopper-Pearson bound for each action, which
is valid pointwise. With $`n = 12`$ and equal means 0.4, each bound alone misses with probability
$`q = 0.0153`$ (below $`\delta`$, because the binomial is discrete); certifying the action with the
largest bound gives exact selected miss rates of 0.0303, 0.0451, 0.0597 and 0.0740 for
$`K = 2, 3, 4, 5`$, equal to $`1 - (1 - q)^K`$ to $`10^{-10}`$, so four pointwise-valid bounds
already exceed $`\delta = 0.05`$ after selection. With unequal means the exact rate lies between
the bounds of (a) and (b) in every case tried, and choosing the action on a first part of the data
and certifying it on a second gives exactly $`q`$, as Corollary 3 says.

## 3. The ensemble bound: ensemble size, correlation, bias and spread

This section is theory step T2 of the roadmap. It gives the miss rate of the ensemble bound
(method 7) in closed form under a Gaussian model, isolates the part that comes from the ensemble
having only $`K = 10`$ members, and states, before the development study is run, what the study
should find.

### 3.1 Result

The method reports $`L = \bar Z - z_{1-\delta} S`$, where $`\bar Z`$ and $`S`$ are the mean and the
sample standard deviation of the $`K`$ members' estimates of $`\Delta`$. Write
$`A = \bar Z - \Delta`$ for the error of the ensemble mean, with mean $`\mu_A`$ and standard
deviation $`\sigma_A`$ over datasets, and $`s^2`$ for the expected within-ensemble variance.

**Proposition 4 (ensemble miss rate).** Let $`K \ge 2`$ and $`0 < \delta < 1/2`$. Suppose
$`A \sim N(\mu_A, \sigma_A^2)`$ with $`\sigma_A > 0`$ and $`(K - 1) S^2 / s^2 \sim \chi^2_{K-1}`$
with $`s > 0`$, independent of $`A`$. With the spread ratio
$`\kappa = s / \sigma_A`$ and the standardised bias $`\lambda = \mu_A / \sigma_A`$,

```math
\mathrm{BMR} = \Pr\bigl(L > \Delta\bigr) = \Pr\bigl(T_{K-1, \lambda} > z_{1-\delta}\, \kappa\bigr),
```

where $`T_{K-1, \lambda}`$ has the noncentral $`t`$ distribution with $`K - 1`$ degrees of freedom
and noncentrality $`\lambda`$. The rate increases with $`\lambda`$ and, because
$`z_{1-\delta} > 0`$, decreases with $`\kappa`$. ($`K \ge 2`$ is needed for $`S`$ to be defined,
and $`\sigma_A, s > 0`$ for the ratio to be well defined; Proposition 8 treats $`S = 0`$.)

*Proof.* $`L > \Delta`$ is the event $`A > z_{1-\delta} S`$, that is
$`(A / \sigma_A) / (S / s) > z_{1-\delta}\, \kappa`$. The numerator is $`N(\lambda, 1)`$, the
denominator is $`\sqrt{\chi^2_{K-1}/(K-1)}`$ and independent of it, so the ratio is
$`T_{K-1,\lambda}`$. Monotonicity follows from the stochastic ordering of the noncentral $`t`$ in
$`\lambda`$. $`\blacksquare`$

**Corollary 4 (the cost of a finite ensemble).** Let the members be exact bootstrap replicates of a
well-specified estimate: $`Z_k = \hat\Delta + \sigma \varepsilon_k`$ with
$`\hat\Delta = \Delta + \sigma W`$ and $`W, \varepsilon_1, \dots, \varepsilon_K`$ independent
standard normal. Then $`\sigma_A^2 = \sigma^2 (1 + 1/K)`$, $`s = \sigma`$, $`\lambda = 0`$ and

```math
\mathrm{BMR} = \Pr\Bigl(t_{K-1} > \frac{z_{1-\delta}}{\sqrt{1 + 1/K}}\Bigr) > \delta \quad \text{for every finite } K .
```

At $`K = 10`$ this is 0.027, 0.076, 0.126 and 0.222 at $`\delta = 0.01, 0.05, 0.10, 0.20`$. An
ensemble of ten members with unbiased Gaussian errors therefore misses 7.6% of the time at a nominal 5%, for
two reasons that do not depend on the MDP: the ensemble mean carries its own Monte Carlo error, and
the normal quantile ignores that $`S`$ is estimated from ten values. The bound
$`\bar Z - t_{K-1, 1-\delta} \sqrt{1 + 1/K}\, S`$ would remove both and has level exactly
$`\delta`$ in this model; it is noted here as a remedy and is not part of the study.

**Correlated members.** If the members' errors around $`\hat\Delta`$ have standard deviation
$`\rho\sigma`$ and pairwise correlation $`r`$, the common part adds to the error of the mean while
the within-ensemble spread shrinks, so

```math
\kappa = \frac{\rho \sqrt{1 - r}}{\sqrt{1 + \rho^2 \bigl(r + (1 - r)/K\bigr)}} .
```

With $`\rho = 1`$ and $`K = 10`$ the miss rate at $`\delta = 0.05`$ is 0.076, 0.187, 0.299 and 0.358
at $`r = 0, 0.5, 0.8, 0.9`$, and tends to $`1/2`$ as $`r \to 1`$. Shared bootstrap targets make the
members' errors strongly correlated, since every member backs up the same values, which is the
mechanism this formula prices.

**Coverage.** Low coverage acts through both parameters. When the certification split rarely or
never visits pairs the candidate relies on, every resample has the same gap, so the bootstrap
spread misses that uncertainty ($`\kappa`$ falls), and the maximum-likelihood model with
self-loops for unvisited pairs is biased ($`\lambda \ne 0`$). Proposition 4 then says how much each
contributes. The Gaussian model itself also fails when a cell mixes datasets that saw the
relevant pairs with datasets that did not, because $`A`$ is then a mixture, not a normal variable.

### 3.2 Checks

`tests/test_theory.py` checks Proposition 4, Corollary 4 and the correlated form by simulation of
the Gaussian model (400,000 draws each, within four standard errors), and checks the formula
against method 7 itself on the two-step problem of `tests/test_certifiers.py` with
$`\Delta = 0`$: with $`\kappa`$ and $`\lambda`$ measured from the method's own output over 3,000
datasets, the predicted and observed miss rates agree within Monte Carlo error, $`\kappa`$ is
within 0.03 of the calibrated value $`(1 + 1/K)^{-1/2} = 0.953`$, and the observed rate is above
0.05. In a run of 6,000 datasets of 80 trajectories the method missed 0.080 against a predicted
0.077; with 400 trajectories it missed 0.079 against 0.076.

### 3.3 Prediction for the development study

This prediction is written, and pushed, before the development study of roadmap step 10 is run. It
was written after the development pilot of 2026-12-26 had been seen (`docs/pilot.md`): the per-cell
miss rates of both ensemble variants on F1 and F3 at $`n = 50`$ and $`1{,}000`$ with 200 datasets
per cell, the pooled rates (0.118 for independent and 0.429 for shared targets at
$`\delta = 0.05`$), and the rate of 0.074 at $`\Delta = 0`$ on the two-step test problem. Those
cells are therefore not used to score it. The prediction is scored on the development cells the
pilot did not contain: every cell of F2, and the cells of F1 and F3 with $`n = 200`$ and
$`n = 5{,}000`$, each with $`R = 1{,}000`$ datasets. No held-out family is involved.

In each scored cell, $`\kappa`$ and $`\lambda`$ are measured from the independent-target ensemble's
own output, as in the check above (the bound is linear in $`z_{1-\delta}`$, so the ensemble mean and
standard deviation follow from the bounds the runner records at $`\delta = 0.05`$ and 0.2), and the
share of datasets whose certification split misses at least one pair with positive occupancy under
the candidate is recorded. Four statements are made, all at $`\delta = 0.05`$, and each is scored by
`offcal.predictions`, committed before the study was run.

*Revision of 2026-12-27.* This subsection replaces its first version, pushed earlier the same day
and also before any study run. The first version asked every qualifying cell to pass a fixed test,
so it would have failed with high probability even if the theory were exactly right: a cell whose
measured $`\kappa`$ and $`\lambda`$ sit at the edge of the window has a true rate of up to 0.102,
and asking each of tens of cells to lie within 0.02 of the formula fails on binomial noise alone.
The statements below are judged on pooled or multiplicity-adjusted statistics, and their operating
characteristics are given. No development-study result had been seen when either version was
written.

**Statement 1 (the ensemble-size effect).** Pooled over the scored cells where the bootstrap is
accurate, meaning a measured $`\kappa \in [0.90, 1.00]`$ and $`|\lambda| \le 0.1`$, the Wilson 95%
lower bound of the miss rate exceeds 0.05. Corollary 4 puts the rate at 0.0756 at the ideal point,
and Proposition 4 puts it between 0.056 and 0.102 over the window. With at least three such cells
the statement holds with probability 1.000 at a true pooled rate of 0.0756 and about 0.026 at a true
rate of 0.05; at 0.06 it holds with probability 0.69 with three cells and 0.99 with ten. With fewer
than three such cells it is reported as not assessable.

**Statement 2 (the formula fits).** In the scored cells where the certification split misses the
candidate's support in at most 10% of datasets, the difference between the observed miss rate and
Proposition 4 at the cell's own measured $`\kappa`$ and $`\lambda`$ is standardised by a bootstrap
over the cell's datasets (2,000 resamples), which carries the binomial error, the error in the
measured $`\kappa`$ and $`\lambda`$, and their correlation. The statement holds if the pooled
standardised difference lies within $`\pm 2.576`$ and no single cell's exceeds the Bonferroni bound
$`z_{1 - 0.005/m}`$ for its $`m`$ cells. In the Gaussian model of Proposition 4 it holds with
probability 0.990, 0.985 and 0.980 for 10, 24 and 48 cells; if the error of the ensemble mean has
$`t_4`$ tails instead, or every miss probability is 0.02 higher than the formula, it holds with
probability 0.000 at each of those sizes.

**Statement 3 (coverage).** The miss rate rises as $`C^*`$ grows: a stratified Cochran-Armitage
trend test over the index of $`\varepsilon`$, which orders $`C^*`$ in every development family, with
one stratum per (family, $`n`$), is positive with one-sided $`p < 0.01`$. Over 8 strata of 6 cells it
holds with probability 0.013 when the rate is flat, 0.66 when it rises by 0.002 per step of
$`\varepsilon`$, and 1.000 when it rises by 0.005 or more.

**Statement 4 (correlated members).** On the same datasets, the shared-target ensemble misses more
often than the independent one (one-sided exact McNemar test, $`p < 0.01`$), and its measured
$`\kappa`$ is below the independent one's in significantly more than half of the scored cells
(one-sided sign test, $`p < 0.01`$). Over 48 cells both hold with probability 1.000 when the shared
variant misses 0.09 of the time against 0.08, and with probability 0.000 when the two are the same.

The operating characteristics are computed with the scoring code itself on simulated cells of
$`R = 1{,}000`$ datasets (`scripts/t2_operating_characteristics.py`, 200 simulations per entry and
300 bootstrap resamples, 1,000 simulations for statement 3). Each statement is reported as holding,
failing or not assessable, with its statistic, and a failed statement is reported as failed.

### 3.4 Dependence, zero spread and the limits of inflation

Proposition 4 assumes that the error of the ensemble mean is Gaussian and independent of the
spread. Without these assumptions the miss rate of the bound $`L_c = \bar Z - c\, z_{1-\delta} S`$,
where $`c \ge 1`$ inflates the spread, still has the representation

```math
\mathrm{BMR}(c) = \Pr\bigl(A > c\, z_{1-\delta} S\bigr) = \mathbb{E}\bigl[\Pr(A > c\, z_{1-\delta} S \mid S)\bigr],
```

and when $`A`$ given $`S`$ is $`N(\mu(S), \sigma^2(S))`$ it equals
$`\mathbb{E}[\bar\Phi((c\, z_{1-\delta} S - \mu(S)) / \sigma(S))]`$. Dependence enters through
$`\mu(\cdot)`$ and $`\sigma(\cdot)`$: if the datasets with small spread are those whose error is
large, as when every member shares the same gap in the data, the miss rate exceeds its value under
independence with the same marginal laws. One consequence holds without any distributional
assumption.

**Proposition 8 (limits of variance inflation).** Let $`0 < \delta < 1/2`$, so that
$`z_{1-\delta} > 0`$. Then $`\mathrm{BMR}(c)`$ is non-increasing in $`c \ge 1`$ and

```math
\lim_{c \to \infty} \mathrm{BMR}(c) = \Pr(S = 0,\ A > 0).
```

Hence some finite inflation brings the miss rate to at most $`\delta`$ if
$`\Pr(S = 0, A > 0) < \delta`$, and none does if $`\Pr(S = 0, A > 0) > \delta`$.

*Proof.* Since $`S \ge 0`$ and $`z_{1-\delta} > 0`$, the events $`\{A > c\, z_{1-\delta} S\}`$
decrease as $`c`$ grows,
and their intersection over $`c`$ is $`\{S = 0, A > 0\}`$: if $`S > 0`$ the inequality fails for
large $`c`$, and if $`S = 0`$ it reads $`A > 0`$. Continuity of probability from above gives the
limit, and monotonicity gives the rest. $`\blacksquare`$

A zero spread with a positive error occurs when every member of the ensemble sees the same data on
the pairs that decide the candidate's value, for example when the shared bootstrap targets of
method 8 make the members agree, or when no resample contains a pair that the candidate relies on
and all members fill it in the same way. `tests/test_posthoc_theory.py` checks Proposition 8 on a
mixture in which 8% of datasets have zero spread and a positive error: the miss rate falls with
$`c`$ but stays above 0.05 for every inflation, tending to 0.08. Proposition 4 fitted to the
pooled moments of such a mixture predicts a rate that inflation can drive to zero, which is the
explicit counterexample to its Gaussian and independence assumptions. Finite-ensemble effects are
the subject of Corollary 4: even under the independent Gaussian ensemble model with unbiased
members, ten members give
$`0.076`$ at a nominal $`0.05`$.

**Measured spread.** Because method 7's bound is $`\bar Z - z_{1-\delta} S`$, the spread of
every recorded dataset is recovered exactly from two of its four recorded levels,

```math
S = \frac{L_{0.2} - L_{0.05}}{z_{0.95} - z_{0.80}},
```

and the levels 0.01 and 0.10 give the same value to within $`10^{-15}`$ of the value range on
every row. In the confirmatory data (post hoc, `results/posthoc.md`, Section 7), taking
$`S \le 10^{-12}`$ of the value range as zero, no dataset of G2, G3, the three G4 arms or G6 has
zero spread. In G5, 1,668 of 24,000 datasets (0.070) do, all at $`\varepsilon \ge 0.75`$ and all
but 6 at $`n \le 200`$; on each, all ten members estimate the improvement as zero to within
$`1.9 \times 10^{-15}`$ of the value range, and the bound misses exactly when the candidate is
worse than the behaviour policy, which happens on 778 of them. So
$`\Pr(S = 0, A > 0) = 0.032`$ (95% interval $`[0.030, 0.035]`$) in G5 for both ensembles; method 7
misses on 0.080 of G5's datasets but on 0.051 of those with positive spread. In G5 the excess of
method 7 is therefore the zero-spread mechanism, and since its limit 0.032 is below 0.05,
Proposition 8 allows a finite inflation to restore the level there, at the cost of widening every
bound. On the other families Proposition 8 does not bind. Their low-coverage rates for method 7,
and its adequate-coverage rates, are of the size that Corollary 4's finite-ensemble term alone
predicts (0.076), which makes the finite number of members the leading candidate explanation
there; this is an interpretation of descriptive results, not a tested claim. A split by whether the
certification half missed a pair that the candidate reaches (Section 6 of the same file) does not
isolate the mechanism: every zero-spread dataset has such a gap, but so do 68% of G5's datasets.

## 4. The posterior bound under a misspecified prior

This section is theory step T3 of the roadmap: a bound on the miss rate of the posterior method
(method 6) when the MDPs are drawn from a prior $`\Pi'`$ other than the prior $`\Pi`$ it assumes.

### 4.1 Result

Given a dataset $`D`$, let $`F_D`$ and $`F'_D`$ be the distribution functions of
$`\Delta(\theta, D)`$ when $`\theta`$ is drawn from the assumed posterior $`\Pi(\cdot \mid D)`$ and
from the true posterior $`\Pi'(\cdot \mid D)`$, and let

```math
d^{+}(D) = \sup_x \bigl(F'_D(x^-) - F_D(x^-)\bigr)_+
```

be the one-sided Kolmogorov distance between them.

**Proposition 5 (misspecified prior).** If $`\theta \sim \Pi'`$, the data are generated from
$`\theta`$ as in (A2), and the method draws $`\theta_1, \dots, \theta_M`$ from $`\Pi(\cdot \mid D)`$
and reports $`\hat L = Z_{(k)}`$ as in Proposition 2, then

```math
\mathrm{BMR}_{\Pi'} \le \frac{k}{M + 1} + \mathbb{E}_{\Pi'}\bigl[d^{+}(D)\bigr].
```

*Proof.* Given $`D`$, the true $`\theta`$ has law $`\Pi'(\cdot \mid D)`$ and is independent of the
draws, so $`Z_0 = \Delta(\theta, D)`$ has distribution function $`F'_D`$ and is independent of
$`Z_{(k)}`$. Hence
$`\Pr(Z_0 < Z_{(k)} \mid D) = \mathbb{E}[F'_D(Z_{(k)}^-) \mid D] \le \mathbb{E}[F_D(Z_{(k)}^-) \mid D] + d^{+}(D)`$.
The first term is $`\Pr(\tilde Z_0 < Z_{(k)} \mid D)`$ for $`\tilde Z_0`$ drawn from $`F_D`$
independently of the draws, which is at most $`k / (M + 1)`$ by Lemma 1, since $`\tilde Z_0`$ and
the draws are exchangeable. Taking expectations over $`D`$ under $`\Pi'`$ gives the result.
$`\blacksquare`$

The extra term is zero when the two posteriors give $`\Delta`$ the same law, and it shrinks as the
data overwhelm the prior on the rows of the kernel that $`\Delta`$ depends on. It is a property of
the posteriors alone, so it can be estimated from posterior draws without knowing the true MDP.

### 4.2 Check and what it predicts for H2

`tests/test_theory.py` checks Proposition 5 by simulation in the setting of §1.5 ($`S = 3`$,
$`A = 2`$, $`H = 3`$, $`n = 4`$, $`M = 39`$, $`\delta = 0.1`$) with true transitions drawn with
concentration 10 while the method assumes 1. The distance $`d^+`$ is estimated from 1,000 draws of
each posterior, which biases it upwards and can only loosen the check. A wider run (1,500
datasets, 2,000 draws of each posterior, or 1,000 datasets at $`n = 400`$) gave:

| true concentration | $`n`$ | miss rate | bound of Proposition 5 |
|---|---|---|---|
| 1 (matched) | 4 | 0.103 | 0.119 |
| 10 | 4 | 0.159 | 0.542 |
| 10 | 40 | 0.261 | 0.463 |
| 10 | 400 | 0.174 | 0.266 |
| 0.1 | 4 | 0.036 | 0.175 |
| 0.1 | 40 | 0.033 | 0.179 |
| 0.1 | 400 | 0.049 | 0.141 |

The bound holds in every case. In the matched row its extra term, 0.019, is pure estimation bias,
since the true distance is zero there. A true prior more concentrated than the assumed one
(concentration 10, transitions close to uniform) makes the posterior bound over-confident, by up to
2.6 times its level here, and the effect fades only slowly with $`n`$, because rows the data rarely
reach keep the prior's influence. A true prior less concentrated than the assumed one
(concentration 0.1) makes it conservative. For H2 this predicts that G4's misspecified arm with
concentration 10 is the one at risk of failing the $`2\delta`$ threshold and the arm with
concentration 0.1 is not; G4 differs from this small MDP in size, density and horizon, so the
direction is predicted and the size is not.

## 5. Certification guarantees and reference-value exactness

The methods make different kinds of claim, and a miss rate above $`\delta`$ means something
different for each. The table names the claim each method's source makes; the study measures, for
all of them alike, the empirical miss rate on the evaluated families, which is a fifth kind of
statement and not a substitute for any of the others.

| Method | Kind of guarantee | Holds for |
|---|---|---|
| 1, HCOPE with the Student-$`t`$ interval | Approximate: exact only if the paired differences are Gaussian | none in finite samples |
| 2, HCOPE with the empirical-Bernstein interval | Distribution-free, finite-sample, for bounded returns | every MDP with returns in the known range |
| 4, WIS percentile bootstrap | Asymptotic | large $`n`$ |
| 5, model-based bootstrap | Asymptotic | large $`n`$, full support |
| 6, Dirichlet posterior | Bayesian: prior-averaged miss rate at most $`\delta`$ (Propositions 1 and 2) | MDPs drawn from its prior, behaviour policy independent of the MDP |
| 7 and 8, ensembles | None (a heuristic; §3 gives its miss rate under a model) | none |
| 9, $`\Pi_b`$-SPIBB | Distribution-free, finite-sample, for its infinite-horizon criterion | every MDP |
| 10 and 11, $`L_1`$ robust model | Distribution-free, finite-sample, for every policy at once | every MDP |
| 12, simulation-calibrated ensemble | Approximate: calibrated in the fitted model, with Monte Carlo error from $`B = 100`$ simulations | none in finite samples |
| 13, bootstrapped linear FQE | Asymptotic, in a well-specified linear MDP | large $`n`$, correct features |

Two consequences are used in the preregistration. The reward-noise ablation adds Gaussian noise
to logged rewards, so returns are no longer bounded and method 2's guarantee does not apply there;
it is reported as a robustness check of the method as implemented, not as a test of its theorem.
Method 12's calibrated level is chosen from 100 simulated miss rates, each a binomial proportion,
so the level itself is random: at a simulated rate near $`\delta = 0.05`$ the standard error of one
simulated rate is about 0.022, which is why its results are read against the ensemble on the same
datasets rather than against $`\delta`$ alone.

**Deterministic evaluation with controlled numerical error.** Reference values are computed by
dynamic programming over the known MDP, without simulation, in binary64 floating point. They are
deterministic, and their rounding error is bounded as follows.

*Arithmetic model.* IEEE 754 binary64 with rounding to nearest and no overflow: for
$`\mathrm{op} \in \{+, -, \times\}`$, $`\mathrm{fl}(x \,\mathrm{op}\, y) = (x \,\mathrm{op}\, y)(1 +
\delta) + \eta`$ with $`|\delta| \le u = 2^{-53}`$, $`|\eta| \le \eta_0 = 2^{-1075}`$, and
$`\eta = 0`$ for addition and subtraction (Higham, 2002, Section 2.2). For a computed inner
product of length $`n`$, $`|\mathrm{fl}(x^\top y) - x^\top y| \le \gamma_n |x|^\top |y| + n\eta_0`$
with $`\gamma_n = nu/(1 - nu)`$, in any order of summation (Higham, 2002, Section 3.1, with the
underflow term of Section 2.2).

*Inputs.* The stored binary64 entries $`P \ge 0`$, $`\pi \ge 0`$, $`R`$ and $`\rho_0 \ge 0`$ define
the MDP whose value $`J_H(\pi)`$ is the reference. Write $`P_\pi(s, t) = \sum_a \pi(a \mid s) P(s, a,
t)`$ and $`r_\pi(s) = \sum_a \pi(a \mid s) R(s, a)`$ in exact arithmetic, and let the normalisation
errors be $`\epsilon = \max_s |\sum_t P_\pi(s, t) - 1|`$, $`\epsilon_\pi = \max_s |\sum_a \pi(a \mid s)
- 1|`$ and $`\epsilon_\rho = |\sum_s \rho_0(s) - 1|`$. Let $`\bar R = \max_{s,a} |R(s,a)|`$,
$`n = S + A + 2`$, $`c_H = \sum_{t<H} \gamma^t`$ and
$`c_H^\epsilon = \sum_{t<H} (\gamma (1 + \epsilon))^t \le (1 + \epsilon)^{H-1} c_H`$.

**Proposition 10 (rounding error of the reference values).** Let $`\hat J(\pi)`$ be $`J_H(\pi)`$
computed by backward induction, $`V_k = r_\pi + \gamma P_\pi V_{k-1}`$ from $`V_0 = 0`$, followed by
$`\rho_0^\top V_H`$, with $`P_\pi`$ and $`r_\pi`$ formed from the stored entries, and suppose
$`nu < 1`$. With the accumulated factor $`\theta = (1 + \gamma_n)^{H+1} (1 + \epsilon_\rho)`$ and
the underflow term $`U = 2 n \eta_0 c_H^\epsilon`$:

(a) for exactly normalised inputs ($`\epsilon = \epsilon_\pi = \epsilon_\rho = 0`$),

```math
|\hat J(\pi) - J_H(\pi)| \le (1 + \gamma_n)^{H+1} \bigl[(\gamma_n\, c_H^2 + \gamma_S\, c_H)\, \bar R + U\bigr];
```

(b) in general,

```math
|\hat J(\pi) - J_H(\pi)| \le \theta \bigl[\bigl(\gamma_n\, (c_H^\epsilon)^2 + \gamma_S\, c_H^\epsilon\bigr)(1 + \epsilon_\pi)\, \bar R + U\bigr] =: E(\pi);
```

(c) a computed improvement satisfies
$`|\hat\Delta - \Delta| \le E(\pi_c) + E(\pi_b) + u\,(|\Delta| + E(\pi_c) + E(\pi_b))`$.

*Proof.* Write $`\bar R' = (1 + \epsilon_\pi)\bar R \ge \|r_\pi\|_\infty`$. By the inner-product
bound, the computed $`\hat P_\pi`$ and $`\hat r_\pi`$ (sums of $`A`$ terms) satisfy
$`|\hat P_\pi - P_\pi| \le \gamma_A P_\pi + A\eta_0`$ entrywise and
$`|\hat r_\pi - r_\pi| \le \gamma_A \bar R' + A\eta_0`$, so the rows of $`|\hat P_\pi|`$ sum to at
most $`(1 + \gamma_A)(1 + \epsilon)`$ plus underflow. The product $`\hat P_\pi \hat V_{k-1}`$ (sums
of $`S`$ terms), the scaling by $`\gamma`$ and the addition of $`\hat r_\pi`$ add an error of at
most $`\gamma_{S+2}`$ relative to the magnitudes involved, and
$`\gamma_a + \gamma_b + \gamma_a\gamma_b \le \gamma_{a+b}`$. Hence one step gives
$`\hat V_k = r_\pi + \gamma P_\pi \hat V_{k-1} + \xi_k`$ with

```math
\|\xi_k\|_\infty \le \gamma_n \bigl(\bar R' + \gamma (1 + \epsilon) \|\hat V_{k-1}\|_\infty\bigr) + 2 n \eta_0 .
```

The error $`e_k = \hat V_k - V_k`$ satisfies $`e_k = \gamma P_\pi e_{k-1} + \xi_k`$, and
$`\|P_\pi\|_\infty \le 1 + \epsilon`$, so $`\|e_k\|_\infty \le \gamma(1 + \epsilon)\|e_{k-1}\|_\infty
+ \|\xi_k\|_\infty`$. The exact values satisfy $`\|V_k\|_\infty \le c_k^\epsilon \bar R'`$, so
$`\|\hat V_{k-1}\|_\infty \le c_{k-1}^\epsilon \bar R' + \|e_{k-1}\|_\infty`$, and
$`\bar R' + \gamma(1 + \epsilon) c_{k-1}^\epsilon \bar R' = c_k^\epsilon \bar R'`$. Therefore

```math
\|e_k\|_\infty \le \gamma (1 + \epsilon)(1 + \gamma_n)\, \|e_{k-1}\|_\infty + \gamma_n c_k^\epsilon \bar R' + 2 n \eta_0 ,
```

and unrolling from $`e_0 = 0`$, with $`c_k^\epsilon \le c_H^\epsilon`$ and
$`\sum_{k=1}^{H} (\gamma(1 + \epsilon))^{H-k} = c_H^\epsilon`$,

```math
\|e_H\|_\infty \le (1 + \gamma_n)^{H} \bigl[\gamma_n (c_H^\epsilon)^2 \bar R' + U\bigr].
```

The final inner product adds $`\gamma_S \|\rho_0\|_1 (\|V_H\|_\infty + \|e_H\|_\infty) + S\eta_0`$,
and $`\|\rho_0\|_1 \le 1 + \epsilon_\rho`$; collecting the factors gives (b), and (a) is the case of
zero normalisation errors. For (c), the computed difference of two computed values is their exact
difference times $`1 + \delta`$ with $`|\delta| \le u`$. $`\blacksquare`$

*Normalisation errors relative to an ideal MDP.* The reference is the MDP of the stored entries.
If an ideal MDP, with rows summing exactly to one, differs from it by at most $`\rho`$ in the
$`L_1`$ norm of each row of $`P_\pi`$ and by at most $`\rho_R`$ in each reward, the same recursion
applied to the difference of the two value sequences gives
$`|J_H^{\text{stored}}(\pi) - J_H^{\text{ideal}}(\pi)| \le c_H^\epsilon (\rho_R + \gamma \rho\,
c_H \bar R')`$. The zero-spread check below uses this distinction for G5.

*Size for this study.* The validation accepts rows of $`P`$, of a policy and $`\rho_0`$ that sum
to one within $`10^{-10}`$, so $`\epsilon \le 3 \times 10^{-10}`$ and
$`\epsilon_\pi, \epsilon_\rho \le 10^{-10}`$; `scripts/numerical_verification.py` evaluates (b) and
(c) with these worst-case values. The inputs actually used are far closer: over 20 draws per arm and
behaviour mix the largest deviation of a transition row's sum from one is
$`6.7 \times 10^{-16}`$, of a behaviour policy's $`4.4 \times 10^{-16}`$, and the binary64 entries of
a candidate row, uniform on at most five actions, sum to one within $`5.6 \times 10^{-17}`$ in
exact arithmetic. With $`\gamma = 0.9`$ and $`H = 50`$ the factor $`\theta (1 + \epsilon)^{2(H-1)}(1 +
\epsilon_\pi)`$ is below $`1 + 10^{-7}`$ and the underflow term below $`10^{-300}`$, so (c) is,
to two significant digits, $`2(\gamma_n c_H^2 + \gamma_S c_H)\bar R + u|\Delta|`$.

With $`\bar R \le 1`$, the bound $`B`$ of (c) on a computed improvement is $`2.3 \times 10^{-13}`$ for G2,
$`8.4 \times 10^{-13}`$ for G3, $`4.7 \times 10^{-13}`$ for the G4 arms, $`1.7 \times 10^{-12}`$ for
G5 and $`1.4 \times 10^{-12}`$ for G6. `scripts/numerical_verification.py` (output in
`results/numerical_verification.md`) evaluates $`B`$ on every recorded confirmatory row and lists
every decision within it. Outside G5 there is none: no bound lies within $`B`$ of the truth, no
true improvement lies within $`B`$ of zero, of the non-improvement tolerance or of the power
threshold, and no concentrability lies within a relative $`10^{-9}`$ of the low-coverage threshold;
the closest bound to the truth is $`1.7 \times 10^{-8}`$ of the value range. On G5, eight datasets,
all at $`\varepsilon = 1`$ and $`n = 50`$, have a computed improvement of exactly zero because the
candidate is the uniform behaviour policy itself (Proposition 7a(b)); recomputed in rational
arithmetic their improvement is exactly zero, and none of the 160 finite recorded miss indicators
on them, at any of the four levels and for any method, differs from the indicator against the exact
improvement.

**Zero ensemble spread.** For the G5 datasets with zero ensemble spread the question is whether
the ten members' estimates are equal in exact arithmetic, and the answer depends on which MDP is
meant. Let the ideal G5 be the gridworld as defined, with move probabilities $`1 - \text{slip}`$ and
$`\text{slip}/3`$, which sum to one, a step cost of exactly $`-1/100`$ on every pair of a non-goal
state and an entry reward of one at the goal; the binary64 G5 stores these numbers, and its pair
costs, formed as $`\sum_b p_b \cdot \text{step}`$, differ from $`-1/100`$ by a few units in the last
place. *Claim.* If in a bootstrap model no state reachable from the start under the actions the two
policies use has a non-zero entry reward, then in the ideal G5 every policy has the value
$`-c_H/100`$ in that model, so the member's estimate of the improvement is exactly zero; in the
binary64 G5 its absolute value is at most $`2 c_H e`$, where $`e`$ is the largest exact difference
between a reachable pair's binary64 cost and $`-1/100`$. *Proof.* Every reachable pair pays
$`c(s,a) + \sum_{s'} \hat P(s' \mid s, a)\, u(s')`$ with $`u = 0`$ on the reachable set, which is
$`-1/100`$ exactly in the ideal G5 and within $`e`$ of it in the binary64 G5; a value is a discounted
sum of $`H`$ such rewards. $`\blacksquare`$ The check of $`u`$ is exact, since the entry rewards are
exactly $`0`$ or $`1`$ in binary64, and $`e`$ is computed in rational arithmetic, so no tolerance
enters. Of the 1,668 zero-spread datasets, 8 have a candidate equal to the behaviour policy (every
member's estimate is then exactly zero for the binary64 G5 itself), 1,659 meet the claim's
condition in all ten bootstrap models, with $`e = 1.2 \times 10^{-16}`$ and hence a binary64
deviation of at most $`2.4 \times 10^{-15}`$ per member, and for the last one the ten estimates of
method 7 are equal in rational arithmetic for the binary64 G5 (for method 8 it keeps its recorded
value). No miss changes, since those datasets' improvements are exactly zero or at least
$`5.5 \times 10^{-7}`$ of the value range from it. The 35 certifications of method 8 on these
datasets, 10 of them false, do not occur for the ideal G5: in the study their positive sign comes
from the binary64 representation of G5's step cost and from rounding, not from the data. No
statistical conclusion depends on rounding: the confirmatory decisions use miss indicators, and none
changes.

The development study's values were checked as follows. The core is tested against rational arithmetic on small random
MDPs (`tests/test_exact_properties.py`), and values computed on a GPU agree with those computed
without it to within $`3 \times 10^{-13}`$ of the value range. Rounding could change a recorded miss
only if a bound lay within that distance of the true improvement. Of the 5,207,892 finite bounds
recorded in the development study, its ablations and its extensions, none lies within
$`10^{-12}`$ of the value range of the truth and two lie within $`10^{-9}`$; the closest is
$`1.7 \times 10^{-10}`$, a thousand times the largest rounding difference observed. No recorded miss
can therefore be an artefact of rounding.

## 6. Statistical foundations of the confirmatory decision rules

This section states the results that the confirmatory protocol (preregistration v1.0) uses beyond
Sections 1 to 5, with their conditions.

**Proposition 6 (no ties in the matched arm).** Fix $`D`$ and suppose the map
$`\theta \mapsto \Delta(\theta, D)`$ is not constant on $`\Theta`$. If the posterior
$`\Pi(\cdot \mid D)`$ is a product of Dirichlet laws with positive parameters, the posterior law of
$`\Delta(\theta, D)`$ has no atoms, Lemma 1 holds with equality, and under (A1) to (A4) the
prior-averaged miss rate of method 6 is exactly $`k / (M + 1)`$ conditionally on every such
$`D`$.

*Proof.* With a finite horizon, $`J_\theta(\pi) = \rho_0^\top \sum_{t=0}^{H-1} \gamma^t
P_\pi^t\, r_\pi`$, where $`P_\pi`$ has entries $`\sum_a \pi(a \mid s)\, \theta(s' \mid s, a)`$, so
$`J_\theta(\pi)`$, and hence $`\Delta(\theta, D)`$, is a polynomial in the entries of $`\theta`$.
Restricted to the affine hull of $`\Theta`$ it is a polynomial in the free coordinates, and it is
not constant there because it is not constant on $`\Theta`$, which has non-empty interior in that
hull. For every $`x`$, $`\{\theta : \Delta(\theta, D) = x\}`$ is then the zero set of a
non-zero polynomial and has Lebesgue measure zero (Mityagin, 2015). A product of Dirichlet laws
with positive parameters is absolutely continuous with respect to that Lebesgue measure, so
$`\Pi(\Delta = x \mid D) = 0`$ for every $`x`$. Given $`D`$, $`Z_0, \dots, Z_M`$ are independent
with this atomless law, so ties among them have probability zero, and Lemma 1 gives equality.
$`\blacksquare`$

When $`\Delta(\cdot, D)`$ is constant, every $`Z_j`$ equals $`Z_0`$, $`\hat L = Z_0`$ and the
dataset contributes no miss, so the miss rate is at most $`k / (M + 1)`$ in every case and equal
to it when constant improvements have probability zero. Proposition 7 in Section 1.6 gives the
exact rate $`k/(M+1)(1 - q)`$, and Proposition 7a shows that in G4 $`q = 0`$ in every cell with
$`\varepsilon < 1`$, while at $`\varepsilon = 1`$ a constant improvement is possible when the
candidate is uniform in every state; none of the recorded datasets of that cell has one. The check
`tests/test_confirmatory_theory.py::test_posterior_draws_of_the_improvement_have_no_ties` finds
1,999 distinct posterior values of $`\Delta`$ in binary64 on stand-in datasets drawn from G4's
law. An equivalence test around 0.05 is therefore the right test for the matched arm: a miss
rate measurably below 0.05 is as much a departure from Proposition 2 as one above it.

**Heterogeneous trials.** Within a family the datasets are independent, but their miss
probabilities differ between cells and, in G3 and G6, between MDP draws. Let $`S`$ be the number of
misses among $`N`$ datasets with miss probabilities $`p_1, \dots, p_N`$ and mean
$`\bar p`$. Hoeffding (1956, Theorem 4) shows that $`\Pr(S \ge c)`$ is at most its value for
$`\mathrm{Bin}(N, \bar p)`$ when $`c \ge N \bar p + 1`$ and at least it when $`c \le N \bar p`$,
and symmetrically for the lower tail. A classification of a family as above or below a
tolerance $`\tau`$ by a Clopper-Pearson interval is an event $`\{S \ge c\}`$ or
$`\{S \le c'\}`$ with critical counts fixed by $`N`$ and $`\tau`$. Hence, whenever the critical
count lies at least one count from $`N \bar p`$, a wrong classification is no more likely, and a
right one no less likely, than the binomial computation in `scripts/confirmatory_oc.py` says; at
$`\bar p = \tau`$, where both classifications are errors, both critical counts lie at least
one count away for every sample size used. The interval is then valid for the mean miss
probability of the family's datasets, which is the quantity the decision concerns.
`tests/test_confirmatory_theory.py::test_heterogeneous_trials_err_no_more_than_the_binomial`
checks this by exact computation of the Poisson-binomial law.

**What the population is.** For G2 and G5, fixed MDPs, the miss rate is over datasets. For G3 and
G6 the 50 MDP draws are fixed by their seeds, so the miss rate is over datasets given those 50
MDPs, and the claim is about each family as fixed here; a draw-clustered bootstrap interval is reported
beside it and decides nothing. For G4 and its two misspecified arms every dataset has its own MDP,
so the rate is over MDPs and datasets together, which is the quantity Propositions 2 and 5
concern.

**Multiplicity.** Investigation I takes five family classifications, each with one-sided error
at most 0.025 at the tolerance, and decides by a majority rule, so its probability of a wrong
verdict at the tolerance is below 0.0005; its secondary decision I-b, on method 12, takes three and
decides by two of three, which gives 0.002 (`results/confirmatory_oc.md`). These figures assume
the same true rate in every family; under the composite null, with families on both sides of the
tolerance, the worst case is larger (about 0.073 and 0.049), and Section 8 gives a procedure that
holds in every case and applies it post hoc.
Investigation II has two parts with separate verdicts, II-a (one equivalence test) and II-b (two
one-sided tests, rejected if either fails), so II-b's probability of a wrong rejection, when both
arms lie at 0.10, is at most 0.05. No other comparison decides anything, and every other interval
in the report is descriptive.

**Approximate and exact.** The Clopper-Pearson interval has coverage at least its nominal level
for a binomial proportion, and by the result above for the mean of heterogeneous trials whenever
the critical counts lie a count from the mean; the Wilson interval used for the development study
is not guaranteed to reach its level and is used there only to describe. The Student-$`t`$ interval
of method 1 is exact only for Gaussian paired differences. A probability printed as 0.000 or
"< 0.0005" in an operating-characteristic table is a rounded positive number, not an
impossibility.

## 7. Traceability from propositions to implementation and tests

| Statement | Where it is used | Implementation | Test |
|---|---|---|---|
| Lemma 1, rank of an order statistic, with ties | method 6's bound index $`k`$ | `posterior.order_statistic_index`, `certifiers.order_statistic_bounds` | `test_posterior.py::test_order_statistic_index_is_exact_at_boundaries`, `test_certifiers.py::test_order_statistic_bounds_match_the_posterior_rule` |
| Propositions 1 and 2, prior-averaged calibration | Investigation II-a | `certifiers.DirichletPosterior`, `posterior.sample_posterior_kernels`, `posterior.batched_policy_values` | `test_posterior.py::test_proposition_2_holds_by_simulation`, `test_certifiers.py::test_proposition_2_at_study_settings_through_the_certifier`, `test_posterior.py::test_batched_values_equal_a_loop_of_exact_evaluations` |
| Assumption (A2), behaviour policy independent of the MDP | G4 and its arms | `heldout.g4_reference_policy`, `confirmatory.environment` | `test_heldout_coverage.py::test_g4_behaviour_policy_does_not_depend_on_the_transitions`, `test_confirmatory.py::test_g4_draws_one_mdp_per_dataset_and_its_policy_ignores_the_kernel` |
| Corollary 1, the posterior conditions on all the data | method 6 | `certifiers.DirichletPosterior` | `test_certifiers.py::test_posterior_certifier_uses_the_whole_dataset_and_is_reproducible` |
| Proposition 3 and Corollary 3, selection on the same data | the candidate split | `benchmark.candidate_policy` | `test_selection.py` (three tests) |
| Candidate tie rule | the candidate | `benchmark._eligible`, `benchmark.candidate_policy` | `test_benchmark.py::test_candidate_keeps_to_tried_actions_when_their_value_equals_the_floor` |
| Proposition 4 and Corollary 4, ensemble miss rate | Investigation I, the shared-target comparator | `certifiers.EnsembleLCB` | `test_theory.py::test_bootstrap_ensemble_of_independent_replicates_by_simulation`, `test_theory.py::test_formula_predicts_the_ensemble_method_on_a_small_problem`, `test_certifiers.py::test_shared_targets_shrink_the_ensemble_spread` |
| Simulation calibration of the ensemble (no guarantee; calibrated in the fitted model) | Investigation I-b | `constructive.SimulationCalibratedEnsemble`, `constructive.calibrated_levels` | `test_constructive.py::test_calibrated_levels_pick_the_largest_qualifying_level`, `test_constructive.py::test_method_12_makes_no_claim_when_no_level_is_calibrated`, `test_constructive.py::test_method_12_simulation_is_calibrated_when_the_model_is_the_truth` |
| Method 12 runs exactly on the low-coverage datasets of G2 to G4 | Investigation I-b | `confirmatory.expected_methods` | `test_confirmatory.py::test_method_12_runs_exactly_on_low_coverage_datasets_of_g2_to_g4` |
| Proposition 5, misspecified prior | Investigation II-b | `certifiers.DirichletPosterior` on `G4c0.1` and `G4c10` | `test_theory.py::test_misspecified_prior_bound_holds_by_simulation` |
| Proposition 6, no ties | the equivalence test of II-a | Section 6 | `test_confirmatory_theory.py::test_posterior_draws_of_the_improvement_have_no_ties` |
| Empirical-Bernstein bound (Maurer and Pontil, 2009) | method 2 | `certifiers.HCOPEBernstein` | `test_certifiers.py::test_maurer_pontil_is_valid_on_bernoulli_data`, `test_anchors.py::test_theorem1_with_c_at_the_range_is_maurer_pontil`, `test_anchors.py::test_bernstein_bound_uses_only_the_data_not_used_to_choose_c` |
| $`L_1`$ concentration (Weissman et al., 2003), bound for every policy | method 10 | `certifiers.RobustModelBound`, `certifiers.weissman_radius`, `certifiers.l1_worst_expectation` | `test_certifiers.py::test_no_improvement_is_certified_at_most_delta_of_the_time`, `test_confirmatory_theory.py::test_robust_model_bound_misses_at_most_delta_on_a_stand_in` |
| Exact values and value range | the truth $`\Delta`$, power | `exact.policy_value`, `exact.value_range` | `test_exact_properties.py::test_policy_value_matches_exact_rational_arithmetic`, `test_exact_properties.py::test_value_range_matches_exact_rational_arithmetic` |
| Exact coverage $`C^*`$ | the low-coverage sets | `exact.concentrability`, `scripts/heldout_coverage.py` | `test_exact.py::test_concentrability_known_values`, `test_heldout_coverage.py::test_g4_low_coverage_set_uses_the_draws_the_datasets_use` |
| Hoeffding (1956), heterogeneous trials | every decision rule | `scripts/confirmatory_oc.py`, `scripts/confirmatory_report.py` | `test_confirmatory_theory.py::test_heterogeneous_trials_err_no_more_than_the_binomial` |
| The confirmatory runner reproduces the development pipeline | every result | `confirmatory.run_dataset` | `test_confirmatory.py::test_runner_matches_the_development_runner` |
| $`J_H`$ against $`J_\infty`$: the reference policy of $`C^*`$ is the greedy policy of the discounted $`Q^*`$ | coverage, reference policies | `coverage.optimal_q`, `exact.optimal_q_finite` | `test_posthoc_theory.py::test_reference_policy_differs_from_the_optimum_at_the_study_horizon`, `test_posthoc_theory.py::test_reference_policy_differs_from_the_finite_horizon_optimum` |
| Propositions 7 and 7a, exact miss rate and when the improvement can be constant | equality in II-a | Section 1.6 | `test_posthoc_theory.py::test_improvement_at_the_two_vertex_kernels_has_the_stated_closed_form`, `test_posthoc_theory.py::test_uniform_candidate_at_epsilon_one_gives_a_constant_improvement_and_no_miss`, `test_posthoc_theory.py::test_recorded_epsilon_one_datasets_have_no_constant_improvement` |
| Proposition 8, limits of variance inflation | interpretation of Investigation I | Section 3.4 | `test_posthoc_theory.py::test_inflation_cannot_push_the_miss_rate_below_the_zero_spread_mass` |
| Composite nulls of the majority rule; Proposition 9, partial conjunction (post hoc) | reanalysis of I and I-b | `scripts/posthoc_analyses.py` | `test_posthoc_theory.py::test_majority_rule_can_exceed_its_equal_rate_error_under_a_composite_null`, `test_posthoc_theory.py::test_partial_conjunction_keeps_its_level_under_the_same_composite_null` |

**Status of each result.** The rank argument of Lemma 1 is the one behind simulation-based
calibration of Bayesian software (Cook, Gelman and Rubin, 2006; Talts et al., 2018), and
Propositions 1 and 2 are its direct application to a posterior lower bound; their contribution
here is the statement of the conditions, including the independence of the behaviour policy and
the role of the candidate split, under which it applies to offline policy improvement.
Proposition 3(a) is a union bound; parts (b) and (c) are derived for this study. Proposition 4
uses the standard noncentral $`t`$ distribution; its use to describe an ensemble lower bound, and
Corollary 4 with the correlated-member form, are derived for this study. Proposition 5 is a
standard coupling argument applied to posterior order statistics. Proposition 6 combines the
zero-set lemma for polynomials (Mityagin, 2015) with absolute continuity of the Dirichlet law;
Propositions 7, 7a and 8 are derived for this study. Proposition 9 is the Bonferroni
partial-conjunction test of Benjamini and Heller (2008). Hoeffding's (1956) theorem on
heterogeneous trials is used as stated. None of these results has an independent review; the
numerical checks in the table above test their consequences, not their proofs.

## 8. Post hoc: composite nulls and partial conjunction

This section was written after the confirmatory results were seen. It corrects a statement about
the multiplicity of Investigation I in Section 6 and in the preregistration, gives a procedure
that is valid without the assumption behind that statement, and applies it to the recorded
results. The preregistered decisions are unchanged and remain those reported in
`results/confirmatory.md`; the reanalysis is reported separately as post hoc.

**What the operating characteristic assumed.** The error probability "below 0.0005" that Section 6
and `results/confirmatory_oc.md` give for Investigation I is computed with the same true miss rate
in every family. The verdict "rejected" claims that at least three of the five families have a
mean miss rate below 0.10. Its null is composite: it holds whenever at most two families are
below, whatever the others' rates. In the least favourable case two families lie far below 0.10,
so that each is classified below with probability close to one, and three lie at 0.10, each
classified below with probability at most 0.025 by the one-sided level of its Clopper-Pearson
interval. The rule then errs when any of the three is classified below, with probability up to
$`1 - 0.975^3 \approx 0.073`$, not 0.0005. For I-b (two of three) the same argument gives
$`1 - 0.975^2 \approx 0.049`$. `tests/test_posthoc_theory.py` reproduces the first figure by
simulation.

**Valid per-family p-values.** For a family with $`N`$ datasets and $`K`$ misses, let the null be
that the mean miss probability $`\bar p`$ of its datasets is at least $`\tau = 0.10`$, and set
$`p = F_{\mathrm{Bin}(N,\tau)}(K)`$ if $`K \le N\tau - 1`$ and $`p = 1`$ otherwise. Under the
null, for every $`u`$, $`\Pr(p \le u) \le u`$: the event $`\{p \le u\}`$ is $`\{K \le k_u\}`$ for
the largest $`k_u \le N\tau - 1`$ with $`F_{\mathrm{Bin}(N,\tau)}(k_u) \le u`$, and by Hoeffding's
theorem (Section 6), since $`k_u \le N\bar p - 1`$, $`\Pr(K \le k_u) \le
F_{\mathrm{Bin}(N,\bar p)}(k_u) \le F_{\mathrm{Bin}(N,\tau)}(k_u) \le u`$, the middle step because
binomial distribution functions decrease in the success probability. The p-value for the
opposite claim is symmetric.

**Proposition 9 (partial conjunction; Benjamini and Heller, 2008).** Let $`p_1, \dots, p_m`$ be
valid p-values for nulls $`H_1, \dots, H_m`$, with no assumption on their dependence, and let
$`p_{(1)} \le \dots \le p_{(m)}`$. For $`1 \le r \le m`$, the p-value
$`p^{r/m} = \min\{1, (m - r + 1)\, p_{(r)}\}`$ for the claim "at least $`r`$ of the nulls are false"
satisfies $`\Pr(p^{r/m} \le \alpha) \le \alpha`$ whenever at most $`r - 1`$ nulls are false.

*Proof.* If at most $`r - 1`$ nulls are false, choose a set $`T`$ of $`m - r + 1`$ true nulls. At
least $`r`$ of the p-values are at most $`p_{(r)}`$, and $`r + (m - r + 1) > m`$, so some
$`i \in T`$ has $`p_i \le p_{(r)}`$. Hence $`\Pr((m - r + 1) p_{(r)} \le \alpha) \le
\Pr(\min_{i \in T} p_i \le \alpha / (m - r + 1)) \le \sum_{i \in T} \alpha/(m - r + 1) = \alpha`$.
$`\blacksquare`$

This is a standard result; its use here is new only in its application to the family-level
decisions of this study. **Application** (post hoc, `scripts/posthoc_analyses.py`,
`results/posthoc.md`, Section 1). For Investigation I, with $`m = 5`$, $`r = 3`$ and the claim
"below 0.10", the per-family p-values are $`5.0 \times 10^{-4}`$ (G2), $`3.3 \times 10^{-6}`$ (G3),
$`3.9 \times 10^{-3}`$ (G4), $`4.9 \times 10^{-26}`$ (G5) and $`2.1 \times 10^{-54}`$ (G6), and
$`p^{3/5} = 3 \times 3.3 \times 10^{-6} = 9.8 \times 10^{-6}`$. For I-b, with $`m = 3`$ and
$`r = 2`$, $`p^{2/3} = 5.5 \times 10^{-61}`$. At level 0.05 both claims are accepted, the same
verdicts as the preregistered rules, now with an error guarantee that holds under every
configuration of the families' rates. Investigation II-b needs no correction: "both arms pass" is
an intersection-union test, whose level is that of each component test. The test of II-a is a
single equivalence test.

**Paired comparisons under heterogeneity.** The post hoc comparisons of two methods on the same
datasets (`results/posthoc.md`, Section 4) use the indicators $`a_i, b_i`$ of a miss by each method
on dataset $`i`$, independent across datasets given the drawn MDPs, with probabilities
$`p_{a,i}, p_{b,i}`$ that vary with $`i`$. Let $`\pi_i = \Pr(a_i \ne b_i)`$ and
$`D_i = a_i - b_i`$, so that $`\mathbb{E} D_i = p_{a,i} - p_{b,i}`$.

*Sharp null, $`p_{a,i} = p_{b,i}`$ for every $`i`$.* Then
$`\Pr(a_i = 1, b_i = 0) = \Pr(a_i = 0, b_i = 1)`$ for every $`i`$, so given the set of discordant
datasets their directions are independent fair coin flips, and the exact McNemar test is exact,
however much $`\pi_i`$ varies.

*Weak null, $`\sum_i (p_{a,i} - p_{b,i}) = 0`$.* The McNemar test is not exact for this null; its
normal approximation is conservative, because $`\operatorname{Var}(\sum_i D_i) = \sum_i (\pi_i -
(\mathbb{E} D_i)^2) \le \sum_i \pi_i`$. A finite-sample test follows. At level $`\alpha`$, let
$`V`$ be the one-sided $`1 - \alpha/2`$ Clopper-Pearson upper bound for $`\sum_i \pi_i`$ computed from
the number of discordant datasets; it is valid for a sum of independent, non-identical indicators by
Hoeffding (1956). Since $`|D_i - \mathbb{E} D_i| \le 2`$ and $`\operatorname{Var}(D_i) \le \pi_i`$,
Bernstein's inequality gives, on the event that $`V`$ is valid,

```math
\Pr\Bigl(\Bigl|\sum_i D_i\Bigr| \ge s\Bigr) \le 2 \exp\Bigl(-\frac{s^2}{2 (V + 2 s / 3)}\Bigr),
```

and the test rejects when this bound is at most $`\alpha/2`$. Its level is at most $`\alpha`$ by a
union bound over the two steps, and its p-value is the smallest such $`\alpha`$. Both sets of
p-values are Holm-adjusted over the table. `tests/test_posthoc_metrics.py` checks that the test
keeps its level on a heterogeneous null in which half the datasets favour each method, and that
the McNemar test keeps its level under a sharp null with varying rates.

**Loss from false certification.** The expected loss $`\mathbb{E}[\max(-\Delta, 0)\,
\mathbf{1}\{L > 0\}]`$, in units of the value range, uses the exact sign of $`\Delta`$, so that a
certified candidate with a tiny positive improvement adds nothing. The false-certification counts
use the study's convention $`\Delta \le 10^{-9}`$ of the value range; in the confirmatory data the
exact condition $`\Delta \le 0`$ gives the same counts in every arm and method.

## Change log

On 2026-12-20, Propositions 1 and 2 were written with proofs. Later the same day the assumptions
were stated, the rank lemma gained its treatment of ties and its equality case, and Corollary 1
(the posterior must condition on the candidate split too), the sharpness remark, the choice
$`M = 1{,}999`$ and the numerical check were added. On 2026-12-27 the check at the study's
settings was added, the document was set in GitHub's mathematics syntax, and sections 2 (selection
bias: Proposition 3 and Corollary 3, with an exact check by enumeration), 3 (the ensemble bound:
Proposition 4, Corollary 4 and the prediction for the development study) and 4 (the misspecified
prior: Proposition 5) were added.

On 2026-12-30 the assumption (A2) was stated in full, Section 5 was added, and for the
confirmatory protocol Section 6 (Proposition 6, heterogeneous trials, the population of each
family, multiplicity) and Section 7 (statements, code and tests) were added.

On 2027-01-01, after the confirmatory results, Section 1.6 (the two objectives, the conditions for
equality, Propositions 7 and 7a and randomised candidates), Section 3.4 (Proposition 8) and Section 8 (the
composite null of the majority rule and Proposition 9, with the post hoc reanalysis) were added,
and the status of each result was stated in Section 7. The multiplicity paragraph of Section 6
now points to Section 8; the preregistration itself is unchanged. Later the same day,
Proposition 7 was restated with the exact rate $`k/(M+1)(1 - q)`$ and
Proposition 7a added for the boundary $`\varepsilon = 1`$, the two-state example was moved to the
study's horizon, Section 3.4 gained the directly measured spread, and Section 8 the paired tests
under heterogeneity and the definition of the loss. On 2027-01-02 the conditions of Propositions 4, 7a and 8 were stated in
full, the case $`k = 0`$ was added to Proposition 7, the estimate of $`q`$ was separated from the
exact formula, and Section 5 gained Proposition 10 with the confirmatory rounding check. Later the
same day the zero-spread check was restated for the ideal and the binary64 G5 separately, the
flagged decisions were rechecked at all four levels, and Proposition 10 gained the normalisation
tolerance. On 2027-01-02 Proposition 10 was restated with its arithmetic model, separate bounds
for exactly and approximately normalised inputs and an explicit accumulated factor.
