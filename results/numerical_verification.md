# Numerical verification of the confirmatory results

Reference values are computed by backward induction in binary64. Proposition 10 (docs/derivations.md, Section 5) bounds the rounding error of a computed improvement by B = 2 (gamma_{S+A+2} c_H^2 + gamma_S c_H) max|R| (1 + 1e-3) + u |Delta|, with u = 2^-53, gamma_n = n u / (1 - n u) and c_H = sum_{t<H} gamma^t. A recorded decision can depend on rounding only if a compared quantity lies within B of its threshold.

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

The largest absolute reward over every draw of G2, G3, G5 and G6 and 300 draws of each G4 arm is 1.0000, so max|R| <= 1 is used for every arm.

## 2. Flagged datasets recomputed in rational arithmetic

| Arm | eps | n | replicate | computed Delta | exact Delta | candidate equals behaviour policy | methods whose recorded miss at 0.05 differs from the exact one |
|---|---|---|---|---|---|---|---|
| G5 | 1 | 50 | 56 | 0.000e+00 | 0.000e+00 | yes | none |
| G5 | 1 | 50 | 562 | 0.000e+00 | 0.000e+00 | yes | none |
| G5 | 1 | 50 | 597 | 0.000e+00 | 0.000e+00 | yes | none |
| G5 | 1 | 50 | 687 | 0.000e+00 | 0.000e+00 | yes | none |
| G5 | 1 | 50 | 726 | 0.000e+00 | 0.000e+00 | yes | none |
| G5 | 1 | 50 | 790 | 0.000e+00 | 0.000e+00 | yes | none |
| G5 | 1 | 50 | 806 | 0.000e+00 | 0.000e+00 | yes | none |
| G5 | 1 | 50 | 991 | 0.000e+00 | 0.000e+00 | yes | none |

Recorded miss indicators at delta = 0.05 that differ from the exact ones: 0.

## 3. Zero ensemble spread in exact arithmetic, G5

| Method | zero spread (S <= 1e-12 VR) | exactly zero (condition or rational check) | misses, recorded | misses, exact | certifications, recorded | certifications, exact | false certifications, recorded | false certifications, exact |
|---|---|---|---|---|---|---|---|---|
| ensemble_independent | 1,668 | 1,668 | 778 | 778 | 0 | 0 | 0 | 0 |
| ensemble_shared | 1,668 | 1,667 | 778 | 778 | 35 | 0 | 10 | 0 |

Checked directly in rational arithmetic, eps 1.0, n 200, replicate 879: the ten members' estimates are equal in rational arithmetic, 0.000e+00, so the spread is exactly zero.

Zero-spread datasets where neither check applies (their decisions are taken as recorded):

- ensemble_shared: eps 1.0, n 200, replicate 879, recorded S = 0.0e+00 VR, bound 0.0e+00 VR, Delta -5.35e-04 VR

On the datasets where a check holds, every member's estimate of the improvement is exactly zero, so the exact bound is zero and a recorded bound of order 1e-16 on either side of zero is rounding. The miss counts do not change, because the true improvement of each of these datasets is either exactly zero (Section 2), where a zero bound does not miss, or at least 5.5e-07 of the value range from zero, more than 10^4 times the rounding bound. The certifications of the shared-target ensemble on these datasets rest only on a positive rounding error and disappear in exact arithmetic. For a dataset left to the recorded values, the recorded bound is exactly 0.0 and the truth is as far from it as above, so its miss does not depend on rounding either.

## 4. Constant improvements in the matched arm (Proposition 7a)

| Arm | datasets at eps = 1 | zero improvement | smallest abs(Delta) / VR |
|---|---|---|---|
| G4 | 4,000 | 0 | 0.402 |
| G4c0.1 | 4,000 | 0 | 0.348 |
| G4c10 | 4,000 | 0 | 0.389 |

With no constant improvement among 4,000 datasets, the 95% Clopper-Pearson upper confidence bound on the cell's q is 0.00092, and on the arm's q, which averages six cells of which five have q = 0, 0.00015; the arm's exact rate 0.05 (1 - q) then lies in [0.049992, 0.05] at that confidence.

