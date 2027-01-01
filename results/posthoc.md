# Post hoc analyses of the confirmatory results

These analyses were specified after the confirmatory results were seen. They are not part of PREREGISTRATION.md v1.0, decide nothing, and are reported as post hoc; the preregistered decisions are in results/confirmatory.md.

## 1. Partial-conjunction reanalysis of Investigations I and I-b

Each family's null for the claim 'below' is that its mean miss probability at delta = 0.05 on low-coverage datasets is at least 0.10, and for 'above' that it is at most 0.10. The partial-conjunction p-value tests the claim that at least r of the m families are below (or above); it is valid whatever the families' true rates are, including mixtures of rates on both sides of 0.10 (docs/derivations.md, Section 8).

### I, method 7: at least 3 of 5

| Family | misses | datasets | rate [95% CI] | p, below 0.10 | p, above 0.10 |
|---|---|---|---|---|---|
| G2 | 1476 | 16,000 | 0.0922 [0.0878, 0.0968] | 5.02e-04 | 1.00e+00 |
| G3 | 281 | 3,600 | 0.0781 [0.0695, 0.0873] | 3.25e-06 | 1.00e+00 |
| G4 | 535 | 5,964 | 0.0897 [0.0826, 0.0972] | 3.86e-03 | 1.00e+00 |
| G5 | 1927 | 24,000 | 0.0803 [0.0769, 0.0838] | 4.88e-26 | 1.00e+00 |
| G6 | 1203 | 17,920 | 0.0671 [0.0635, 0.0709] | 2.08e-54 | 1.00e+00 |

Partial-conjunction p-value, at least 3 below: 9.75e-06; at least 3 above: 1.00e+00. At level 0.05: at least 3 below, the same verdict as the preregistered 'rejected'.

### I-b, method 12: at least 2 of 3

| Family | misses | datasets | rate [95% CI] | p, below 0.10 | p, above 0.10 |
|---|---|---|---|---|---|
| G2 | 775 | 16,000 | 0.0484 [0.0452, 0.0519] | 1.12e-126 | 1.00e+00 |
| G3 | 157 | 3,600 | 0.0436 [0.0372, 0.0508] | 2.86e-36 | 1.00e+00 |
| G4 | 254 | 5,964 | 0.0426 [0.0376, 0.0480] | 2.76e-61 | 1.00e+00 |

Partial-conjunction p-value, at least 2 below: 5.51e-61; at least 2 above: 1.00e+00. At level 0.05: at least 2 below, the same verdict as the preregistered 'supported'.

## 2. Decision-level metrics at delta = 0.05

FCR is the false-certification rate Pr(L > 0, Delta <= 0); FDR is the share of certifications that are false, Pr(Delta <= 0 | L > 0), shown only when there are certifications; loss is E[max(-Delta, 0) 1{L > 0}] in units of the value range, which uses the exact sign of Delta; non-improving is the share of datasets whose candidate does not improve; overstatement is the mean of L - Delta over the misses, in units of the value range, which measures by how much a missed bound overstates the improvement.

| Arm | Method | certified | non-improving | miss rate | FCR [95% CI] | FDR | loss | overstatement | power |
|---|---|---|---|---|---|---|---|---|---|
| G2 | hcope_eb | 0.000 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G2 | posterior | 0.985 | 0.000 | 0.0056 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0062 | 1.000 |
| G2 | ensemble_shared | 0.987 | 0.000 | 0.4620 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.1205 | 0.987 |
| G2 | ensemble_independent | 0.952 | 0.000 | 0.0857 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0876 | 0.953 |
| G2 | robust_model | 0.208 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | -- | 0.217 |
| G2 | ensemble_calibrated | 0.802 | 0.000 | 0.0484 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0817 | 0.836 |
| G3 | hcope_eb | 0.000 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G3 | posterior | 1.000 | 0.000 | 0.0020 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0020 | 1.000 |
| G3 | ensemble_shared | 1.000 | 0.000 | 0.4354 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0064 | 1.000 |
| G3 | ensemble_independent | 1.000 | 0.000 | 0.0700 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0049 | 1.000 |
| G3 | robust_model | 0.403 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | -- | 0.403 |
| G3 | ensemble_calibrated | 0.985 | 0.000 | 0.0436 | 0.0000 [0.0000, 0.0010] | 0.0000 | 0.00e+00 | 0.0094 | 0.985 |
| G4 | hcope_eb | 0.000 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G4 | posterior | 1.000 | 0.000 | 0.0513 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0022 | 1.000 |
| G4 | ensemble_shared | 1.000 | 0.000 | 0.4433 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0074 | 1.000 |
| G4 | ensemble_independent | 1.000 | 0.000 | 0.0810 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0075 | 1.000 |
| G4 | robust_model | 0.634 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | -- | 0.634 |
| G4 | ensemble_calibrated | 0.924 | 0.000 | 0.0426 | 0.0000 [0.0000, 0.0006] | 0.0000 | 0.00e+00 | 0.0092 | 0.924 |
| G4c0.1 | hcope_eb | 0.000 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G4c0.1 | posterior | 1.000 | 0.000 | 0.0282 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0031 | 1.000 |
| G4c0.1 | ensemble_shared | 1.000 | 0.000 | 0.4448 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0071 | 1.000 |
| G4c0.1 | ensemble_independent | 1.000 | 0.000 | 0.0808 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0077 | 1.000 |
| G4c0.1 | robust_model | 0.680 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | -- | 0.680 |
| G4c10 | hcope_eb | 0.000 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G4c10 | posterior | 1.000 | 0.000 | 0.0541 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0020 | 1.000 |
| G4c10 | ensemble_shared | 1.000 | 0.000 | 0.4440 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0074 | 1.000 |
| G4c10 | ensemble_independent | 0.999 | 0.000 | 0.0819 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0076 | 0.999 |
| G4c10 | robust_model | 0.627 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | -- | 0.627 |
| G5 | hcope_eb | 0.000 | 0.095 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G5 | posterior | 0.520 | 0.095 | 0.0284 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0879 | 0.598 |
| G5 | ensemble_shared | 0.775 | 0.095 | 0.3621 | 0.0047 [0.0038, 0.0056] | 0.0060 | 3.54e-04 | 0.0354 | 0.879 |
| G5 | ensemble_independent | 0.664 | 0.095 | 0.0803 | 0.0001 [0.0000, 0.0004] | 0.0002 | 1.51e-05 | 0.0103 | 0.762 |
| G5 | robust_model | 0.000 | 0.095 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G6 | hcope_eb | 0.000 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | -- | 0.00e+00 | -- | 0.000 |
| G6 | posterior | 1.000 | 0.000 | 0.0064 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0011 | 1.000 |
| G6 | ensemble_shared | 1.000 | 0.000 | 0.4096 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0034 | 1.000 |
| G6 | ensemble_independent | 1.000 | 0.000 | 0.0642 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | 0.0024 | 1.000 |
| G6 | robust_model | 0.406 | 0.000 | 0.0000 | 0.0000 [0.0000, 0.0002] | 0.0000 | 0.00e+00 | -- | 0.406 |

False certification above uses the study's convention, Delta <= 1e-9 of the value range; with the exact condition Delta <= 0 the counts are the same in every row. Certifications whose bound is positive but at most 1e-12 of the value range, a positive sign produced by rounding: G5 ensemble_shared: 35.

### By coverage level and sample size, ensemble with independent targets and posterior bound

| Arm | Method | coverage | n | datasets | miss rate | FCR | certified | power |
|---|---|---|---|---|---|---|---|---|
| G2 | ensemble_independent | low | 50 | 4,000 | 0.1288 | 0.0000 | 0.760 | 0.719 |
| G2 | ensemble_independent | low | 200 | 4,000 | 0.0958 | 0.0000 | 0.950 | 0.949 |
| G2 | ensemble_independent | low | 1000 | 4,000 | 0.0762 | 0.0000 | 1.000 | 1.000 |
| G2 | ensemble_independent | low | 5000 | 4,000 | 0.0683 | 0.0000 | 1.000 | 1.000 |
| G2 | ensemble_independent | adequate | 50 | 2,000 | 0.0675 | 0.0000 | 1.000 | 1.000 |
| G2 | ensemble_independent | adequate | 200 | 2,000 | 0.0595 | 0.0000 | 1.000 | 1.000 |
| G2 | ensemble_independent | adequate | 1000 | 2,000 | 0.0835 | 0.0000 | 1.000 | 1.000 |
| G2 | ensemble_independent | adequate | 5000 | 2,000 | 0.0800 | 0.0000 | 1.000 | 1.000 |
| G2 | posterior | low | 50 | 4,000 | 0.0000 | 0.0000 | 0.910 | 1.000 |
| G2 | posterior | low | 200 | 4,000 | 0.0005 | 0.0000 | 1.000 | 1.000 |
| G2 | posterior | low | 1000 | 4,000 | 0.0025 | 0.0000 | 1.000 | 1.000 |
| G2 | posterior | low | 5000 | 4,000 | 0.0120 | 0.0000 | 1.000 | 1.000 |
| G2 | posterior | adequate | 50 | 2,000 | 0.0000 | 0.0000 | 1.000 | 1.000 |
| G2 | posterior | adequate | 200 | 2,000 | 0.0010 | 0.0000 | 1.000 | 1.000 |
| G2 | posterior | adequate | 1000 | 2,000 | 0.0110 | 0.0000 | 1.000 | 1.000 |
| G2 | posterior | adequate | 5000 | 2,000 | 0.0255 | 0.0000 | 1.000 | 1.000 |
| G3 | ensemble_independent | low | 50 | 900 | 0.0833 | 0.0000 | 1.000 | 1.000 |
| G3 | ensemble_independent | low | 200 | 900 | 0.0667 | 0.0000 | 1.000 | 1.000 |
| G3 | ensemble_independent | low | 1000 | 900 | 0.0822 | 0.0000 | 1.000 | 1.000 |
| G3 | ensemble_independent | low | 5000 | 900 | 0.0800 | 0.0000 | 1.000 | 1.000 |
| G3 | ensemble_independent | adequate | 50 | 5,100 | 0.0571 | 0.0000 | 0.999 | 0.999 |
| G3 | ensemble_independent | adequate | 200 | 5,100 | 0.0755 | 0.0000 | 1.000 | 1.000 |
| G3 | ensemble_independent | adequate | 1000 | 5,100 | 0.0676 | 0.0000 | 1.000 | 1.000 |
| G3 | ensemble_independent | adequate | 5000 | 5,100 | 0.0741 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | low | 50 | 900 | 0.0000 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | low | 200 | 900 | 0.0000 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | low | 1000 | 900 | 0.0000 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | low | 5000 | 900 | 0.0056 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | adequate | 50 | 5,100 | 0.0012 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | adequate | 200 | 5,100 | 0.0004 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | adequate | 1000 | 5,100 | 0.0004 | 0.0000 | 1.000 | 1.000 |
| G3 | posterior | adequate | 5000 | 5,100 | 0.0063 | 0.0000 | 1.000 | 1.000 |
| G4 | ensemble_independent | low | 50 | 1,506 | 0.1082 | 0.0000 | 0.995 | 0.995 |
| G4 | ensemble_independent | low | 200 | 1,454 | 0.0901 | 0.0000 | 0.999 | 0.999 |
| G4 | ensemble_independent | low | 1000 | 1,506 | 0.0863 | 0.0000 | 1.000 | 1.000 |
| G4 | ensemble_independent | low | 5000 | 1,498 | 0.0741 | 0.0000 | 1.000 | 1.000 |
| G4 | ensemble_independent | adequate | 50 | 4,494 | 0.0826 | 0.0000 | 1.000 | 1.000 |
| G4 | ensemble_independent | adequate | 200 | 4,546 | 0.0704 | 0.0000 | 1.000 | 1.000 |
| G4 | ensemble_independent | adequate | 1000 | 4,494 | 0.0806 | 0.0000 | 1.000 | 1.000 |
| G4 | ensemble_independent | adequate | 5000 | 4,502 | 0.0789 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | low | 50 | 1,506 | 0.0452 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | low | 200 | 1,454 | 0.0481 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | low | 1000 | 1,506 | 0.0598 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | low | 5000 | 1,498 | 0.0434 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | adequate | 50 | 4,494 | 0.0541 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | adequate | 200 | 4,546 | 0.0471 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | adequate | 1000 | 4,494 | 0.0552 | 0.0000 | 1.000 | 1.000 |
| G4 | posterior | adequate | 5000 | 4,502 | 0.0520 | 0.0000 | 1.000 | 1.000 |
| G5 | ensemble_independent | low | 50 | 6,000 | 0.1283 | 0.0002 | 0.224 | 0.327 |
| G5 | ensemble_independent | low | 200 | 6,000 | 0.0545 | 0.0000 | 0.589 | 0.673 |
| G5 | ensemble_independent | low | 1000 | 6,000 | 0.0607 | 0.0003 | 0.859 | 0.914 |
| G5 | ensemble_independent | low | 5000 | 6,000 | 0.0777 | 0.0000 | 0.982 | 1.000 |
| G5 | posterior | low | 50 | 6,000 | 0.0947 | 0.0000 | 0.000 | 0.000 |
| G5 | posterior | low | 200 | 6,000 | 0.0178 | 0.0000 | 0.267 | 0.305 |
| G5 | posterior | low | 1000 | 6,000 | 0.0010 | 0.0000 | 0.833 | 0.885 |
| G5 | posterior | low | 5000 | 6,000 | 0.0000 | 0.0000 | 0.982 | 1.000 |
| G6 | ensemble_independent | low | 50 | 4,480 | 0.0266 | 0.0000 | 1.000 | 1.000 |
| G6 | ensemble_independent | low | 200 | 4,480 | 0.0850 | 0.0000 | 1.000 | 1.000 |
| G6 | ensemble_independent | low | 1000 | 4,480 | 0.0786 | 0.0000 | 1.000 | 1.000 |
| G6 | ensemble_independent | low | 5000 | 4,480 | 0.0783 | 0.0000 | 1.000 | 1.000 |
| G6 | ensemble_independent | adequate | 50 | 1,520 | 0.0138 | 0.0000 | 0.999 | 0.999 |
| G6 | ensemble_independent | adequate | 200 | 1,520 | 0.0704 | 0.0000 | 1.000 | 1.000 |
| G6 | ensemble_independent | adequate | 1000 | 1,520 | 0.0671 | 0.0000 | 1.000 | 1.000 |
| G6 | ensemble_independent | adequate | 5000 | 1,520 | 0.0704 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | low | 50 | 4,480 | 0.0007 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | low | 200 | 4,480 | 0.0020 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | low | 1000 | 4,480 | 0.0127 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | low | 5000 | 4,480 | 0.0109 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | adequate | 50 | 1,520 | 0.0020 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | adequate | 200 | 1,520 | 0.0013 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | adequate | 1000 | 1,520 | 0.0112 | 0.0000 | 1.000 | 1.000 |
| G6 | posterior | adequate | 5000 | 1,520 | 0.0086 | 0.0000 | 1.000 | 1.000 |

## 3. Miss rate at the four nominal levels

| Arm | Method | delta = 0.01 | delta = 0.05 | delta = 0.1 | delta = 0.2 |
|---|---|---|---|---|---|
| G2 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G2 | posterior | 0.0012 | 0.0056 | 0.0137 | 0.0323 |
| G2 | ensemble_shared | 0.4512 | 0.4620 | 0.4684 | 0.4757 |
| G2 | ensemble_independent | 0.0405 | 0.0857 | 0.1278 | 0.2167 |
| G2 | robust_model | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G2 | ensemble_calibrated | 0.0186 | 0.0484 | 0.0862 | 0.1633 |
| G3 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G3 | posterior | 0.0004 | 0.0020 | 0.0045 | 0.0105 |
| G3 | ensemble_shared | 0.4127 | 0.4354 | 0.4478 | 0.4624 |
| G3 | ensemble_independent | 0.0260 | 0.0700 | 0.1168 | 0.2107 |
| G3 | robust_model | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G3 | ensemble_calibrated | 0.0156 | 0.0436 | 0.0831 | 0.1614 |
| G4 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4 | posterior | 0.0102 | 0.0513 | 0.1008 | 0.2010 |
| G4 | ensemble_shared | 0.4185 | 0.4433 | 0.4560 | 0.4733 |
| G4 | ensemble_independent | 0.0329 | 0.0810 | 0.1336 | 0.2257 |
| G4 | robust_model | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4 | ensemble_calibrated | 0.0151 | 0.0426 | 0.0827 | 0.1618 |
| G4c0.1 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4c0.1 | posterior | 0.0079 | 0.0282 | 0.0532 | 0.1024 |
| G4c0.1 | ensemble_shared | 0.4211 | 0.4448 | 0.4580 | 0.4735 |
| G4c0.1 | ensemble_independent | 0.0334 | 0.0808 | 0.1310 | 0.2254 |
| G4c0.1 | robust_model | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4c10 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4c10 | posterior | 0.0109 | 0.0541 | 0.1120 | 0.2206 |
| G4c10 | ensemble_shared | 0.4181 | 0.4440 | 0.4576 | 0.4741 |
| G4c10 | ensemble_independent | 0.0324 | 0.0819 | 0.1298 | 0.2246 |
| G4c10 | robust_model | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G5 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G5 | posterior | 0.0198 | 0.0284 | 0.0357 | 0.0438 |
| G5 | ensemble_shared | 0.3518 | 0.3621 | 0.3689 | 0.3767 |
| G5 | ensemble_independent | 0.0536 | 0.0803 | 0.1050 | 0.1552 |
| G5 | robust_model | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G6 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G6 | posterior | 0.0042 | 0.0064 | 0.0077 | 0.0096 |
| G6 | ensemble_shared | 0.3872 | 0.4096 | 0.4208 | 0.4352 |
| G6 | ensemble_independent | 0.0263 | 0.0642 | 0.1061 | 0.1862 |
| G6 | robust_model | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 4. Paired comparisons of miss indicators on identical datasets

At delta = 0.05, on datasets that both methods were run on; 'a only' counts datasets where the first method missed and the second did not, and 'difference' is the difference of the two miss rates. The datasets are independent given the MDP draws, but their miss probabilities differ from dataset to dataset, so two nulls are tested, and inference is conditional on the drawn MDPs. The exact McNemar test is exact for the sharp null that the two methods have equal miss probabilities on every dataset. The mean test is a finite-sample, conservative test of the weaker null that they are equal on average over the datasets (a Hoeffding bound on the discordance combined with Bernstein's inequality; docs/derivations.md, Section 8). Both sets of p-values are Holm-adjusted over the whole table.

| Arm | a | b | datasets | a only | b only | difference | McNemar, Holm p | mean test, Holm p |
|---|---|---|---|---|---|---|---|---|
| G2 | ensemble_independent | ensemble_shared | all | 11 | 9041 | -0.3763 | 0.00e+00 | 2.37e-303 |
| G2 | ensemble_independent | posterior | all | 1975 | 53 | +0.0801 | 0.00e+00 | 7.22e-169 |
| G2 | posterior | robust_model | all | 135 | 0 | +0.0056 | 1.84e-40 | 7.27e-12 |
| G3 | ensemble_independent | ensemble_shared | all | 7 | 8776 | -0.3654 | 0.00e+00 | 2.37e-303 |
| G3 | ensemble_independent | posterior | all | 1660 | 27 | +0.0680 | 0.00e+00 | 2.52e-144 |
| G3 | posterior | robust_model | all | 47 | 0 | +0.0020 | 1.42e-14 | 1.71e-04 |
| G4 | ensemble_independent | ensemble_shared | all | 14 | 8711 | -0.3624 | 0.00e+00 | 2.37e-303 |
| G4 | ensemble_independent | posterior | all | 1475 | 764 | +0.0296 | 6.68e-51 | 1.38e-32 |
| G4 | posterior | robust_model | all | 1232 | 0 | +0.0513 | 0.00e+00 | 6.25e-110 |
| G4c0.1 | ensemble_independent | ensemble_shared | all | 14 | 8749 | -0.3640 | 0.00e+00 | 2.37e-303 |
| G4c0.1 | ensemble_independent | posterior | all | 1728 | 465 | +0.0526 | 4.50e-169 | 3.16e-85 |
| G4c0.1 | posterior | robust_model | all | 677 | 0 | +0.0282 | 3.51e-203 | 6.77e-60 |
| G4c10 | ensemble_independent | ensemble_shared | all | 7 | 8697 | -0.3621 | 0.00e+00 | 2.37e-303 |
| G4c10 | ensemble_independent | posterior | all | 1455 | 788 | +0.0278 | 7.17e-45 | 3.37e-29 |
| G4c10 | posterior | robust_model | all | 1298 | 0 | +0.0541 | 0.00e+00 | 7.11e-116 |
| G5 | ensemble_independent | ensemble_shared | all | 3 | 6767 | -0.2818 | 0.00e+00 | 2.37e-303 |
| G5 | ensemble_independent | posterior | all | 1781 | 535 | +0.0519 | 1.42e-154 | 7.20e-81 |
| G5 | posterior | robust_model | all | 681 | 0 | +0.0284 | 2.39e-204 | 3.29e-60 |
| G6 | ensemble_independent | ensemble_shared | all | 3 | 8294 | -0.3455 | 0.00e+00 | 2.37e-303 |
| G6 | ensemble_independent | posterior | all | 1527 | 140 | +0.0578 | 9.39e-294 | 8.88e-114 |
| G6 | posterior | robust_model | all | 153 | 0 | +0.0064 | 1.05e-45 | 2.41e-13 |
| G2 | ensemble_independent | ensemble_calibrated | low coverage | 939 | 238 | +0.0438 | 6.69e-98 | 6.44e-48 |
| G3 | ensemble_independent | ensemble_calibrated | low coverage | 179 | 55 | +0.0344 | 3.32e-16 | 5.40e-08 |
| G4 | ensemble_independent | ensemble_calibrated | low coverage | 377 | 96 | +0.0471 | 6.41e-40 | 4.80e-19 |

## 5. Heterogeneity across MDP draws, ensemble with independent targets

Per-draw miss rates at delta = 0.05 over the 480 datasets of each draw (all coverage levels, so the pooled rates differ from the low-coverage rates of Investigation I), and a draw-clustered bootstrap interval (10,000 resamples of the 50 draws, seed 0) for the pooled rate.

| Arm | pooled rate | clustered 95% interval | draws | min | median | max | draws above 0.10 |
|---|---|---|---|---|---|---|---|
| G3 | 0.0700 | [0.0664, 0.0737] | 50 | 0.0479 | 0.0677 | 0.0979 | 0 |
| G6 | 0.0642 | [0.0599, 0.0686] | 50 | 0.0229 | 0.0635 | 0.1104 | 1 |

## 6. Ensemble misses and unseen support

Datasets split by whether the certification half missed a state-action pair that the candidate reaches. A gap makes every bootstrap member share it, but it does not force their estimates to agree; Section 7 measures the spread itself.

| Arm | Method | datasets with gap | miss rate, gap | miss rate, no gap |
|---|---|---|---|---|
| G2 | ensemble_independent | 591 | 0.0829 | 0.0858 |
| G2 | ensemble_shared | 591 | 0.4602 | 0.4620 |
| G2 | posterior | 591 | 0.0000 | 0.0058 |
| G3 | ensemble_independent | 337 | 0.0504 | 0.0703 |
| G3 | ensemble_shared | 337 | 0.2760 | 0.4376 |
| G3 | posterior | 337 | 0.0000 | 0.0020 |
| G4 | ensemble_independent | 220 | 0.3773 | 0.0782 |
| G4 | ensemble_shared | 220 | 0.5045 | 0.4428 |
| G4 | posterior | 220 | 0.0591 | 0.0513 |
| G5 | ensemble_independent | 16,410 | 0.0812 | 0.0783 |
| G5 | ensemble_shared | 16,410 | 0.3151 | 0.4639 |
| G5 | posterior | 16,410 | 0.0415 | 0.0000 |
| G6 | ensemble_independent | 3,853 | 0.0223 | 0.0722 |
| G6 | ensemble_shared | 3,853 | 0.2569 | 0.4388 |
| G6 | posterior | 3,853 | 0.0013 | 0.0073 |

## 7. Zero ensemble spread, measured directly

The spread S of methods 7 and 8 is recovered from the recorded bounds at two levels (the bound is mean - z S, so S = (L_0.2 - L_0.05) / (z_0.95 - z_0.80)); the bounds at 0.01 and 0.10 give the same S to within 1e-15 of the value range on every row. S counts as zero when it is at most 1e-12 of the value range, that is when all ten members agree up to rounding. Proposition 8 says that no inflation of the spread brings the miss rate below Pr(S = 0, miss). Intervals are 95% Clopper-Pearson.

| Arm | Method | zero spread | zero spread and miss [95% CI] | miss rate | miss rate when S > 0 |
|---|---|---|---|---|---|
| G2 | ensemble_independent | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.0857 | 0.0857 |
| G2 | ensemble_shared | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.4620 | 0.4620 |
| G3 | ensemble_independent | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.0700 | 0.0700 |
| G3 | ensemble_shared | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.4354 | 0.4354 |
| G4 | ensemble_independent | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.0810 | 0.0810 |
| G4 | ensemble_shared | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.4433 | 0.4433 |
| G4c0.1 | ensemble_independent | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.0808 | 0.0808 |
| G4c0.1 | ensemble_shared | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.4448 | 0.4448 |
| G4c10 | ensemble_independent | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.0819 | 0.0819 |
| G4c10 | ensemble_shared | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.4440 | 0.4440 |
| G5 | ensemble_independent | 1,668 (0.0695) | 0.0324 [0.0302, 0.0347] | 0.0803 | 0.0515 |
| G5 | ensemble_shared | 1,668 (0.0695) | 0.0324 [0.0302, 0.0347] | 0.3621 | 0.3543 |
| G6 | ensemble_independent | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.0642 | 0.0642 |
| G6 | ensemble_shared | 0 (0.0000) | 0.0000 [0.0000, 0.0002] | 0.4096 | 0.4096 |

Zero spread occurs only in G5, and there only at high behaviour-policy noise and small samples. By cell, method 7:

| eps | zero spread | zero spread and miss |
|---|---|---|
| 0 | 0.0000 | 0.0000 |
| 0.25 | 0.0000 | 0.0000 |
| 0.5 | 0.0000 | 0.0000 |
| 0.75 | 0.0097 | 0.0003 |
| 0.9 | 0.1220 | 0.0470 |
| 1 | 0.2853 | 0.1472 |

| n | zero spread | zero spread and miss |
|---|---|---|
| 50 | 0.2123 | 0.1103 |
| 200 | 0.0647 | 0.0193 |
| 1000 | 0.0010 | 0.0000 |
| 5000 | 0.0000 | 0.0000 |

On every zero-spread dataset the ensemble's estimated improvement is zero to within 1.9e-15 of the value range, so its bound is zero; the misses among them are the 778 datasets whose candidate is in fact worse than the behaviour policy, by at most 0.017 of the value range. Every zero-spread dataset has a certification half that missed a pair the candidate reaches, but so do 68% of all G5 datasets, which is why the split in Section 6 does not isolate this mechanism.

