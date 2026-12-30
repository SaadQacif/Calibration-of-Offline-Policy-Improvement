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

**L1**

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| Ens. indep. | 0.034 [0.029, 0.039] | 0.999 | 1.328 | 0.000 | 0.148 |
| Calibrated ens. (12) | 0.028 [0.024, 0.033] | 0.999 | 1.328 | 0.000 | 0.117 |
| Calibrated ens. (12), time-outs as failures | 0.027 [0.023, 0.032] | 0.970 | 1.328 | 0.000 | 0.117 |

140 datasets went over the 60 s limit on the machine that ran them and were rerun to time them; the second line counts them as no claim. Counted as misses instead, the miss rate is 0.056.

Cells with Wilson lower bound above 0.05: 0 of 24; for the uncalibrated ensemble on the same datasets: 1.

## Linear family L1

| Method | miss rate at 0.05 | certified | mean true improvement | share worse than behaviour | mean slack when certified |
|---|---|---|---|---|---|
| HCOPE t | 0.000 [0.000, 0.000] | 0.000 | 1.328 | 0.000 | -- |
| HCOPE EB | 0.000 [0.000, 0.000] | 0.000 | 1.328 | 0.000 | -- |
| WIS boot | 0.000 [0.000, 0.000] | 0.000 | 1.328 | 0.000 | -- |
| Model boot | 0.021 [0.019, 0.023] | 0.999 | 1.328 | 0.000 | 0.154 |
| Posterior | 0.112 [0.108, 0.116] | 1.000 | 1.328 | 0.000 | 0.105 |
| Ens. indep. | 0.035 [0.033, 0.038] | 0.999 | 1.328 | 0.000 | 0.148 |
| Ens. shared | 0.211 [0.206, 0.216] | 1.000 | 1.328 | 0.000 | 0.080 |
| Robust model | 0.000 [0.000, 0.000] | 0.078 | 1.328 | 0.000 | 1.214 |
| Bootstrapped FQE (13) | 0.052 [0.050, 0.055] | 1.000 | 1.328 | 0.000 | 0.020 |
| SPIBB | 0.000 [0.000, 0.000] | 0.000 | 1.288 | 0.000 | -- |
| Uniform robust (11) | 0.000 [0.000, 0.000] | 0.084 | 1.354 | 0.000 | 1.247 |

Per cell, miss rate at 0.05:

| n | ε | Model boot | Posterior | Ens. indep. | Bootstrapped FQE (13) |
|---|---|---|---|---|---|
| 50 | 0 | 0.000 | 0.000 | 0.000 | 0.046 |
| 50 | 0.25 | 0.000 | 0.000 | 0.000 | 0.061 |
| 50 | 0.5 | 0.000 | 0.000 | 0.000 | 0.060 |
| 50 | 0.75 | 0.001 | 0.002 | 0.001 | 0.063 |
| 50 | 0.9 | 0.000 | 0.004 | 0.000 | 0.065 |
| 50 | 1 | 0.001 | 0.002 | 0.001 | 0.051 |
| 200 | 0 | 0.000 | 0.073 | 0.007 | 0.057 |
| 200 | 0.25 | 0.001 | 0.068 | 0.008 | 0.050 |
| 200 | 0.5 | 0.002 | 0.092 | 0.006 | 0.049 |
| 200 | 0.75 | 0.006 | 0.099 | 0.013 | 0.062 |
| 200 | 0.9 | 0.007 | 0.091 | 0.012 | 0.031 |
| 200 | 1 | 0.007 | 0.089 | 0.010 | 0.055 |
| 1000 | 0 | 0.028 | 0.156 | 0.046 | 0.058 |
| 1000 | 0.25 | 0.020 | 0.180 | 0.042 | 0.048 |
| 1000 | 0.5 | 0.017 | 0.227 | 0.048 | 0.051 |
| 1000 | 0.75 | 0.033 | 0.221 | 0.066 | 0.047 |
| 1000 | 0.9 | 0.035 | 0.214 | 0.061 | 0.058 |
| 1000 | 1 | 0.049 | 0.223 | 0.061 | 0.046 |
| 5000 | 0 | 0.062 | 0.135 | 0.095 | 0.055 |
| 5000 | 0.25 | 0.046 | 0.125 | 0.065 | 0.048 |
| 5000 | 0.5 | 0.043 | 0.140 | 0.080 | 0.049 |
| 5000 | 0.75 | 0.052 | 0.177 | 0.081 | 0.053 |
| 5000 | 0.9 | 0.052 | 0.191 | 0.077 | 0.045 |
| 5000 | 1 | 0.041 | 0.178 | 0.066 | 0.046 |
