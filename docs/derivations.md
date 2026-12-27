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

## Change log

On 2026-12-20, Propositions 1 and 2 were written with proofs. Later the same day the assumptions
were stated, the rank lemma gained its treatment of ties and its equality case, and Corollary 1
(the posterior must condition on the candidate split too), the sharpness remark, the choice
$`M = 1{,}999`$ and the numerical check were added. On 2026-12-27 the check at the study's
settings was added, the document was set in GitHub's mathematics syntax, and section 2 (selection
bias: Proposition 3 and Corollary 3, with an exact check by enumeration) was added.
