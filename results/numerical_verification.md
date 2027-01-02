# Numerical verification of the confirmatory results

Reference values are computed by backward induction in binary64. Proposition 10 (docs/derivations.md, Section 5) bounds the rounding error of a computed improvement by B = E(pi_c) + E(pi_b) + u (|Delta| + E(pi_c) + E(pi_b)), where E is the bound of its part (b), evaluated here with the largest normalisation errors the study's validation admits (3e-10 for the rows of P_pi, 1e-10 for a policy and for the start distribution). To two significant digits B = 2 (gamma_{S+A+2} c_H^2 + gamma_S c_H) max|R| + u |Delta|, with u = 2^-53, gamma_n = n u / (1 - n u) and c_H = sum_{t<H} gamma^t. A recorded decision can depend on rounding only if a compared quantity lies within B of its threshold.

## 1. Decisions within the rounding bound

| Arm | S | A | max abs reward | B (absolute) | rows | bound within B of the truth | truth within B of 0 | of 1e-9 VR | of 0.1 VR | C* within 1e-9 of 10 | closest bound to the truth (VR) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G2 | 6 | 2 | 1 | 2.3e-13 | 136,000 | 0 | 0 | 0 | 0 | 0 | 1.1e-07 |
| G3 | 30 | 3 | 1 | 8.4e-13 | 123,600 | 0 | 0 | 0 | 0 | 0 | 2.3e-08 |
| G4 | 15 | 3 | 1 | 4.7e-13 | 125,964 | 0 | 0 | 0 | 0 | 0 | 5.6e-08 |
| G4c0.1 | 15 | 3 | 1 | 4.7e-13 | 120,000 | 0 | 0 | 0 | 0 | 0 | 1.7e-08 |
| G4c10 | 15 | 3 | 1 | 4.7e-13 | 120,000 | 0 | 0 | 0 | 0 | 0 | 8.3e-08 |
| G5 | 64 | 4 | 1 | 1.7e-12 | 120,000 | 96 | 40 | 0 | 0 | 0 | 0.0e+00 |
| G6 | 50 | 5 | 1 | 1.4e-12 | 120,000 | 0 | 0 | 0 | 0 | 0 | 1.9e-08 |
Normalisation: over 20 draws per arm and behaviour mix, the largest deviation of a transition row's sum from one is 6.7e-16 and of a behaviour policy's row sum 4.4e-16; a candidate row is uniform on k <= 5 actions, whose binary64 entries sum, in exact arithmetic, to one within 5.6e-17. All are far below the worst cases (3e-10 and 1e-10) with which Proposition 10(b) is evaluated above.


The largest absolute reward over every draw of G2, G3, G5 and G6 and 300 draws of each G4 arm is 1.0000, so max|R| <= 1 is used for every arm.

## 2. Flagged datasets recomputed in rational arithmetic

The true improvement of every flagged dataset is recomputed in rational arithmetic, exactly for the binary64 MDP and policies the study used, and every recorded miss indicator on it, at each of the four levels and for every method, is compared with the indicator against the exact improvement. The methods' bounds are taken as recorded: this section checks the truth, Section 3 the ensembles' bounds.

| Arm | eps | n | replicate | computed Delta | exact Delta | candidate equals behaviour policy | indicators compared | indicators that differ |
|---|---|---|---|---|---|---|---|---|
| G5 | 1 | 50 | 56 | 0.000e+00 | 0.000e+00 | yes | 20 | none |
| G5 | 1 | 50 | 562 | 0.000e+00 | 0.000e+00 | yes | 20 | none |
| G5 | 1 | 50 | 597 | 0.000e+00 | 0.000e+00 | yes | 20 | none |
| G5 | 1 | 50 | 687 | 0.000e+00 | 0.000e+00 | yes | 20 | none |
| G5 | 1 | 50 | 726 | 0.000e+00 | 0.000e+00 | yes | 20 | none |
| G5 | 1 | 50 | 790 | 0.000e+00 | 0.000e+00 | yes | 20 | none |
| G5 | 1 | 50 | 806 | 0.000e+00 | 0.000e+00 | yes | 20 | none |
| G5 | 1 | 50 | 991 | 0.000e+00 | 0.000e+00 | yes | 20 | none |

Of 160 finite recorded miss indicators on the flagged datasets, at all four levels, 0 differ from the indicator against the exact improvement.

## 3. Zero ensemble spread in exact arithmetic, G5

Each G5 dataset with zero recorded spread is classed by the first check that applies. (a) The candidate equals the behaviour policy, so every member's estimate is exactly zero for the binary64 MDP itself. (b) In every one of the ten bootstrap models, no state reachable from the start pays a non-zero entry reward: then, for the gridworld as defined, every reachable pair costs the step cost exactly and every member's estimate is exactly zero; the binary64 MDP stores those costs with an exact error at most e, so each member's estimate for it is at most 2 c_H e in magnitude. (c) The ten members' estimates, evaluated in rational arithmetic for the binary64 MDP, are equal (method 7 only). Otherwise the recorded values are kept.

| Method | zero spread (S <= 1e-12 VR) | (a) | (b) | (c) | none | misses, recorded | misses, exact | certifications, recorded | certifications, exact | false certifications, recorded | false certifications, exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ensemble_independent | 1,668 | 8 | 1,659 | 1 | 0 | 778 | 778 | 0 | 0 | 0 | 0 |
| ensemble_shared | 1,668 | 8 | 1,659 | 0 | 1 | 778 | 778 | 35 | 0 | 10 | 0 |

Zero-spread datasets where no check applies (their decisions are taken as recorded):

- ensemble_shared: eps 1.0, n 200, replicate 879, recorded bound 0.0e+00 VR, Delta -5.35e-04 VR

The largest exact deviation of a reachable binary64 cost from the ideal step cost in class (b) is e = 1.20e-16, so each member's estimate for the binary64 MDP is at most 2 c_H e = 2.39e-15 in magnitude, before the rounding of its own evaluation (Proposition 10), and every recorded bound in class (b) lies within that sum of zero. "Exact" in the table means the ideal gridworld for class (b) and the binary64 MDP for classes (a) and (c). The miss counts do not change, because the true improvement of each of these datasets is either exactly zero (Section 2), where a zero bound does not miss, or at least 5.5e-07 of the value range from zero, far beyond both effects. The certifications of the shared-target ensemble on these datasets do not occur for the ideal gridworld: in the study their sign is set by the binary64 representation of G5's step cost and by rounding, not by the data. For a dataset left to the recorded values, the recorded bound is exactly 0.0 and the truth is as far from it as above, so its miss does not depend on rounding either.

## 4. Constant improvements in the matched arm (Proposition 7a)

| Arm | datasets at eps = 1 | zero improvement | smallest abs(Delta) / VR |
|---|---|---|---|
| G4 | 4,000 | 0 | 0.402 |
| G4c0.1 | 4,000 | 0 | 0.348 |
| G4c10 | 4,000 | 0 | 0.389 |

With no constant improvement among 4,000 datasets, the 95% Clopper-Pearson upper confidence bound on the cell's q is 0.00092, and on the arm's q, which averages six cells of which five have q = 0, 0.00015; the arm's exact rate 0.05 (1 - q) then lies in [0.049992, 0.05] at that confidence.

