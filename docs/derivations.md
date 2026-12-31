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

**Proposition 4 (ensemble miss rate).** Suppose $`A \sim N(\mu_A, \sigma_A^2)`$ and
$`(K - 1) S^2 / s^2 \sim \chi^2_{K-1}`$, independent of $`A`$. With the spread ratio
$`\kappa = s / \sigma_A`$ and the standardised bias $`\lambda = \mu_A / \sigma_A`$,

```math
\mathrm{BMR} = \Pr\bigl(L > \Delta\bigr) = \Pr\bigl(T_{K-1, \lambda} > z_{1-\delta}\, \kappa\bigr),
```

where $`T_{K-1, \lambda}`$ has the noncentral $`t`$ distribution with $`K - 1`$ degrees of freedom
and noncentrality $`\lambda`$. The rate increases with $`\lambda`$ and decreases with $`\kappa`$.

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
ensemble of ten perfect bootstrap members therefore misses 7.6% of the time at a nominal 5%, for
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

**Numerical exactness.** "Exact" values are exact in the sense that the true MDP is known and its
policy values are computed by dynamic programming over it, without simulation; the arithmetic is
double-precision floating point. The core is tested against rational arithmetic on small random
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
to it when constant improvements have probability zero. In G4 the reference policy has every
entry positive and the candidate is deterministic, so they differ in every state; constancy then
needs a polynomial identity between the drawn rewards and the drawn policy, which has probability
zero under their continuous laws. The check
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
decides by two of three, which gives 0.002 (`results/confirmatory_oc.md`).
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
