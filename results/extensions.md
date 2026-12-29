## Method 11 against method 10


**F1**

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Robust model (10), split candidate | 0.000 [0.000, 0.000] | 0.608 | 2.488 | 0.000 | 1.183 |
| Uniform robust (11) | 0.000 [0.000, 0.000] | 0.625 | 2.465 | 0.000 | 1.197 |

**F2**

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Robust model (10), split candidate | 0.000 [0.000, 0.000] | 0.000 | 0.366 | 0.010 | -- |
| Uniform robust (11) | 0.000 [0.000, 0.000] | 0.000 | 0.132 | 0.152 | -- |

**F3**

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Robust model (10), split candidate | 0.000 [0.000, 0.000] | 0.126 | 2.254 | 0.000 | 2.058 |
| Uniform robust (11) | 0.000 [0.000, 0.000] | 0.200 | 0.733 | 0.081 | 1.379 |

## Method 12 against the ensemble it calibrates (the same 200 datasets per cell, every fifth replicate of the study)


**F1**

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Ens. indep. | 0.083 [0.076, 0.091] | 1.000 | 2.488 | 0.000 | 0.047 |
| Calibrated ens. (12) | 0.046 [0.040, 0.052] | 0.996 | 2.488 | 0.000 | 0.061 |

Cells with Wilson lower bound above 0.05: 1 of 24; for the uncalibrated ensemble on the same datasets: 13.

**F2**

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Ens. indep. | 0.123 [0.114, 0.133] | 0.904 | 0.366 | 0.011 | 0.090 |
| Calibrated ens. (12) | 0.072 [0.065, 0.080] | 0.716 | 0.366 | 0.011 | 0.094 |

Cells with Wilson lower bound above 0.05: 7 of 24; for the uncalibrated ensemble on the same datasets: 16.

**F3**

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Ens. indep. | 0.110 [0.101, 0.119] | 0.950 | 2.243 | 0.000 | 0.144 |
| Calibrated ens. (12) | 0.068 [0.061, 0.076] | 0.848 | 2.243 | 0.000 | 0.114 |

Cells with Wilson lower bound above 0.05: 2 of 24; for the uncalibrated ensemble on the same datasets: 13.

**L1** (eps in [0.0, 0.25], where the study has run)

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Ens. indep. | 0.035 [0.027, 0.045] | 0.998 | 0.952 | 0.000 | 0.126 |
| Calibrated ens. (12) | 0.026 [0.019, 0.035] | 1.000 | 0.952 | 0.000 | 0.101 |
| Calibrated ens. (12), time-outs as failures | 0.025 [0.018, 0.034] | 0.968 | 0.952 | 0.000 | 0.101 |

51 datasets went over the 60 s limit on the machine that ran them and were rerun to time them; the second line counts them as no claim. Counted as misses instead, the miss rate is 0.057.

Cells with Wilson lower bound above 0.05: 0 of 8; for the uncalibrated ensemble on the same datasets: 1.
