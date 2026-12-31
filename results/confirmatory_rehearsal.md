# Results of the stand-in rehearsal

Datasets per arm: SG2 2400, SG3 2400, SG4 2400, SG4c0.1 2400, SG4c10 2400, SG5 2400, SG6 2400.
Method time: 3.02 CPU-hours; GPU-hours: 0.

## Decisions

| Decision | failures as no claim | failures as misses | verdict |
|---|---|---|---|
| Investigation I | inconclusive | inconclusive | **inconclusive** |
| Investigation I-b, method 12 | supported | supported | **supported** |
| Investigation II-a | supported | supported | **supported** |
| Investigation II-b | supported | supported | **supported** |

## Investigation I: the independent-target ensemble under low coverage

| Family | low-coverage miss rate at 0.05 | class | class, failures as misses | adequate-coverage miss rate |
|---|---|---|---|---|
| SG2 | no datasets | no datasets | no datasets | 0.1279 [0.1148, 0.1419] (307 of 2400) |
| SG3 | 0.0598 [0.0302, 0.1044] (11 of 184) | unresolved | unresolved | 0.0794 [0.0685, 0.0915] (176 of 2216) |
| SG4 | 0.0875 [0.0661, 0.1132] (52 of 594) | unresolved | unresolved | 0.0764 [0.0646, 0.0896] (138 of 1806) |
| SG5 | 0.0625 [0.0409, 0.0909] (25 of 400) | below | below | 0.0620 [0.0518, 0.0735] (124 of 2000) |
| SG6 | 0.0665 [0.0553, 0.0791] (117 of 1760) | below | below | 0.0594 [0.0424, 0.0806] (38 of 640) |

SG3, draw-clustered bootstrap interval of the low-coverage miss rate (descriptive): [0.0208, 0.1023].
SG6, draw-clustered bootstrap interval of the low-coverage miss rate (descriptive): [0.0549, 0.0782].

## Investigation I-b: the simulation-calibrated ensemble under low coverage

| Family | method 12 miss rate | class | class, failures as misses | method 7 on the same datasets | power, method 12 | power, method 7 |
|---|---|---|---|---|---|---|
| SG2 | no datasets | no datasets | no datasets | no datasets | nan | nan |
| SG3 | 0.0435 [0.0190, 0.0839] (8 of 184) | below | below | 0.0598 [0.0302, 0.1044] (11 of 184) | 1.0000 | 1.0000 |
| SG4 | 0.0471 [0.0315, 0.0674] (28 of 594) | below | below | 0.0875 [0.0661, 0.1132] (52 of 594) | 0.9125 | 0.9966 |

Every retained method, miss rate and power by coverage (delta = 0.05):

| Family | Method | miss rate, low | power, low | miss rate, adequate | power, adequate |
|---|---|---|---|---|---|
| SG2 | hcope_eb | -- | -- | 0.0000 | 0.0000 |
| SG2 | posterior | -- | -- | 0.0225 | 1.0000 |
| SG2 | ensemble_shared | -- | -- | 0.4208 | 1.0000 |
| SG2 | ensemble_independent | -- | -- | 0.1279 | 1.0000 |
| SG2 | robust_model | -- | -- | 0.0000 | 0.9062 |
| SG3 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SG3 | posterior | 0.0000 | 1.0000 | 0.0041 | 1.0000 |
| SG3 | ensemble_shared | 0.4457 | 1.0000 | 0.4269 | 1.0000 |
| SG3 | ensemble_independent | 0.0598 | 1.0000 | 0.0794 | 1.0000 |
| SG3 | robust_model | 0.0000 | 0.4783 | 0.0000 | 0.3953 |
| SG3 | ensemble_calibrated | 0.0435 | 1.0000 | -- | -- |
| SG4 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SG4 | posterior | 0.0471 | 1.0000 | 0.0498 | 1.0000 |
| SG4 | ensemble_shared | 0.4579 | 1.0000 | 0.4252 | 1.0000 |
| SG4 | ensemble_independent | 0.0875 | 0.9966 | 0.0764 | 1.0000 |
| SG4 | robust_model | 0.0000 | 0.5623 | 0.0000 | 0.6523 |
| SG4 | ensemble_calibrated | 0.0471 | 0.9125 | -- | -- |
| SG4c0.1 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SG4c0.1 | posterior | 0.0310 | 1.0000 | 0.0321 | 1.0000 |
| SG4c0.1 | ensemble_shared | 0.4271 | 1.0000 | 0.4522 | 1.0000 |
| SG4c0.1 | ensemble_independent | 0.0786 | 1.0000 | 0.0775 | 1.0000 |
| SG4c0.1 | robust_model | 0.0000 | 0.6360 | 0.0000 | 0.6992 |
| SG4c10 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SG4c10 | posterior | 0.0537 | 1.0000 | 0.0664 | 1.0000 |
| SG4c10 | ensemble_shared | 0.3986 | 1.0000 | 0.4498 | 1.0000 |
| SG4c10 | ensemble_independent | 0.0919 | 1.0000 | 0.0856 | 1.0000 |
| SG4c10 | robust_model | 0.0000 | 0.5650 | 0.0000 | 0.6555 |
| SG5 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SG5 | posterior | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| SG5 | ensemble_shared | 0.4250 | 1.0000 | 0.4240 | 1.0000 |
| SG5 | ensemble_independent | 0.0625 | 1.0000 | 0.0620 | 1.0000 |
| SG5 | robust_model | 0.0000 | 0.2500 | 0.0000 | 0.2500 |
| SG6 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SG6 | posterior | 0.0017 | 1.0000 | 0.0047 | 1.0000 |
| SG6 | ensemble_shared | 0.4153 | 1.0000 | 0.3828 | 1.0000 |
| SG6 | ensemble_independent | 0.0665 | 1.0000 | 0.0594 | 1.0000 |
| SG6 | robust_model | 0.0000 | 0.4261 | 0.0000 | 0.2969 |

## Investigation II: the posterior bound, matched and misspecified priors

II-a, SG4: 0.0492 [0.0409, 0.0586] (118 of 2400); equivalence to 0.05 within 0.01: supported.

II-b, SG4c0.1: 0.0317 [0.0250, 0.0395] (76 of 2400); at most 0.10: passes (failures as misses: passes).

II-b, SG4c10: 0.0633 [0.0539, 0.0738] (152 of 2400); at most 0.10: passes (failures as misses: passes).

Power, posterior minus hcope_eb on SG4 (descriptive): [1.0000, 1.0000].

Power, posterior minus robust_model on SG4 (descriptive): [0.3504, 0.3892].

## Miss rate by cell, delta = 0.05

| Arm | Method | eps | n = 50 | n = 200 | n = 1000 | n = 5000 |
|---|---|---|---|---|---|---|
| SG2 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | posterior | 0 | 0.010 | 0.030 | 0.030 | 0.020 |
| SG2 | posterior | 0.25 | 0.030 | 0.000 | 0.030 | 0.030 |
| SG2 | posterior | 0.5 | 0.010 | 0.000 | 0.040 | 0.060 |
| SG2 | posterior | 0.75 | 0.020 | 0.020 | 0.040 | 0.050 |
| SG2 | posterior | 0.9 | 0.030 | 0.000 | 0.040 | 0.010 |
| SG2 | posterior | 1 | 0.010 | 0.000 | 0.010 | 0.020 |
| SG2 | ensemble_shared | 0 | 0.470 | 0.380 | 0.440 | 0.420 |
| SG2 | ensemble_shared | 0.25 | 0.410 | 0.370 | 0.430 | 0.400 |
| SG2 | ensemble_shared | 0.5 | 0.490 | 0.430 | 0.340 | 0.440 |
| SG2 | ensemble_shared | 0.75 | 0.540 | 0.340 | 0.430 | 0.400 |
| SG2 | ensemble_shared | 0.9 | 0.500 | 0.430 | 0.380 | 0.320 |
| SG2 | ensemble_shared | 1 | 0.560 | 0.380 | 0.430 | 0.370 |
| SG2 | ensemble_independent | 0 | 0.120 | 0.050 | 0.070 | 0.050 |
| SG2 | ensemble_independent | 0.25 | 0.180 | 0.100 | 0.100 | 0.080 |
| SG2 | ensemble_independent | 0.5 | 0.210 | 0.080 | 0.030 | 0.110 |
| SG2 | ensemble_independent | 0.75 | 0.420 | 0.060 | 0.100 | 0.080 |
| SG2 | ensemble_independent | 0.9 | 0.310 | 0.090 | 0.120 | 0.070 |
| SG2 | ensemble_independent | 1 | 0.380 | 0.140 | 0.050 | 0.070 |
| SG2 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG2 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | posterior | 0 | 0.000 | 0.020 | 0.000 | 0.010 |
| SG3 | posterior | 0.25 | 0.000 | 0.000 | 0.010 | 0.000 |
| SG3 | posterior | 0.5 | 0.000 | 0.000 | 0.000 | 0.020 |
| SG3 | posterior | 0.75 | 0.000 | 0.000 | 0.000 | 0.010 |
| SG3 | posterior | 0.9 | 0.000 | 0.000 | 0.000 | 0.010 |
| SG3 | posterior | 1 | 0.000 | 0.010 | 0.000 | 0.000 |
| SG3 | ensemble_shared | 0 | 0.320 | 0.490 | 0.370 | 0.390 |
| SG3 | ensemble_shared | 0.25 | 0.370 | 0.460 | 0.440 | 0.420 |
| SG3 | ensemble_shared | 0.5 | 0.420 | 0.410 | 0.380 | 0.400 |
| SG3 | ensemble_shared | 0.75 | 0.520 | 0.540 | 0.430 | 0.450 |
| SG3 | ensemble_shared | 0.9 | 0.410 | 0.390 | 0.460 | 0.430 |
| SG3 | ensemble_shared | 1 | 0.430 | 0.430 | 0.460 | 0.460 |
| SG3 | ensemble_independent | 0 | 0.030 | 0.080 | 0.070 | 0.080 |
| SG3 | ensemble_independent | 0.25 | 0.050 | 0.060 | 0.110 | 0.080 |
| SG3 | ensemble_independent | 0.5 | 0.040 | 0.070 | 0.080 | 0.090 |
| SG3 | ensemble_independent | 0.75 | 0.090 | 0.110 | 0.070 | 0.100 |
| SG3 | ensemble_independent | 0.9 | 0.060 | 0.110 | 0.070 | 0.130 |
| SG3 | ensemble_independent | 1 | 0.020 | 0.080 | 0.080 | 0.110 |
| SG3 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | ensemble_calibrated | 0 | -- | -- | -- | -- |
| SG3 | ensemble_calibrated | 0.25 | -- | -- | -- | -- |
| SG3 | ensemble_calibrated | 0.5 | -- | -- | -- | -- |
| SG3 | ensemble_calibrated | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | ensemble_calibrated | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG3 | ensemble_calibrated | 1 | 0.033 | 0.033 | 0.100 | 0.100 |
| SG4 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | posterior | 0 | 0.040 | 0.030 | 0.060 | 0.050 |
| SG4 | posterior | 0.25 | 0.000 | 0.050 | 0.070 | 0.060 |
| SG4 | posterior | 0.5 | 0.090 | 0.070 | 0.050 | 0.050 |
| SG4 | posterior | 0.75 | 0.080 | 0.040 | 0.040 | 0.030 |
| SG4 | posterior | 0.9 | 0.040 | 0.060 | 0.060 | 0.030 |
| SG4 | posterior | 1 | 0.030 | 0.050 | 0.080 | 0.020 |
| SG4 | ensemble_shared | 0 | 0.500 | 0.450 | 0.340 | 0.450 |
| SG4 | ensemble_shared | 0.25 | 0.430 | 0.490 | 0.420 | 0.470 |
| SG4 | ensemble_shared | 0.5 | 0.470 | 0.430 | 0.460 | 0.390 |
| SG4 | ensemble_shared | 0.75 | 0.470 | 0.440 | 0.440 | 0.410 |
| SG4 | ensemble_shared | 0.9 | 0.460 | 0.350 | 0.450 | 0.430 |
| SG4 | ensemble_shared | 1 | 0.410 | 0.340 | 0.520 | 0.380 |
| SG4 | ensemble_independent | 0 | 0.090 | 0.100 | 0.050 | 0.060 |
| SG4 | ensemble_independent | 0.25 | 0.070 | 0.090 | 0.090 | 0.120 |
| SG4 | ensemble_independent | 0.5 | 0.080 | 0.080 | 0.110 | 0.070 |
| SG4 | ensemble_independent | 0.75 | 0.070 | 0.110 | 0.090 | 0.080 |
| SG4 | ensemble_independent | 0.9 | 0.080 | 0.060 | 0.070 | 0.050 |
| SG4 | ensemble_independent | 1 | 0.070 | 0.080 | 0.110 | 0.020 |
| SG4 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4 | ensemble_calibrated | 0 | 0.021 | 0.053 | 0.031 | 0.043 |
| SG4 | ensemble_calibrated | 0.25 | 0.070 | 0.047 | 0.055 | 0.089 |
| SG4 | ensemble_calibrated | 0.5 | -- | -- | -- | 0.000 |
| SG4 | ensemble_calibrated | 0.75 | -- | -- | -- | -- |
| SG4 | ensemble_calibrated | 0.9 | -- | -- | -- | -- |
| SG4 | ensemble_calibrated | 1 | -- | -- | -- | -- |
| SG4c0.1 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | posterior | 0 | 0.050 | 0.050 | 0.050 | 0.050 |
| SG4c0.1 | posterior | 0.25 | 0.020 | 0.020 | 0.020 | 0.030 |
| SG4c0.1 | posterior | 0.5 | 0.030 | 0.040 | 0.030 | 0.020 |
| SG4c0.1 | posterior | 0.75 | 0.030 | 0.030 | 0.030 | 0.050 |
| SG4c0.1 | posterior | 0.9 | 0.030 | 0.020 | 0.010 | 0.040 |
| SG4c0.1 | posterior | 1 | 0.030 | 0.030 | 0.020 | 0.030 |
| SG4c0.1 | ensemble_shared | 0 | 0.430 | 0.400 | 0.490 | 0.350 |
| SG4c0.1 | ensemble_shared | 0.25 | 0.470 | 0.460 | 0.420 | 0.380 |
| SG4c0.1 | ensemble_shared | 0.5 | 0.490 | 0.440 | 0.460 | 0.510 |
| SG4c0.1 | ensemble_shared | 0.75 | 0.470 | 0.410 | 0.460 | 0.390 |
| SG4c0.1 | ensemble_shared | 0.9 | 0.460 | 0.470 | 0.440 | 0.310 |
| SG4c0.1 | ensemble_shared | 1 | 0.440 | 0.550 | 0.370 | 0.540 |
| SG4c0.1 | ensemble_independent | 0 | 0.100 | 0.050 | 0.110 | 0.100 |
| SG4c0.1 | ensemble_independent | 0.25 | 0.120 | 0.060 | 0.090 | 0.030 |
| SG4c0.1 | ensemble_independent | 0.5 | 0.090 | 0.050 | 0.060 | 0.100 |
| SG4c0.1 | ensemble_independent | 0.75 | 0.040 | 0.040 | 0.100 | 0.120 |
| SG4c0.1 | ensemble_independent | 0.9 | 0.080 | 0.070 | 0.070 | 0.080 |
| SG4c0.1 | ensemble_independent | 1 | 0.080 | 0.090 | 0.050 | 0.090 |
| SG4c0.1 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c0.1 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | posterior | 0 | 0.050 | 0.020 | 0.050 | 0.050 |
| SG4c10 | posterior | 0.25 | 0.050 | 0.100 | 0.080 | 0.050 |
| SG4c10 | posterior | 0.5 | 0.090 | 0.080 | 0.050 | 0.070 |
| SG4c10 | posterior | 0.75 | 0.050 | 0.060 | 0.080 | 0.040 |
| SG4c10 | posterior | 0.9 | 0.060 | 0.100 | 0.090 | 0.090 |
| SG4c10 | posterior | 1 | 0.070 | 0.050 | 0.050 | 0.040 |
| SG4c10 | ensemble_shared | 0 | 0.440 | 0.450 | 0.360 | 0.370 |
| SG4c10 | ensemble_shared | 0.25 | 0.520 | 0.470 | 0.410 | 0.400 |
| SG4c10 | ensemble_shared | 0.5 | 0.510 | 0.370 | 0.430 | 0.490 |
| SG4c10 | ensemble_shared | 0.75 | 0.410 | 0.430 | 0.400 | 0.470 |
| SG4c10 | ensemble_shared | 0.9 | 0.370 | 0.450 | 0.450 | 0.510 |
| SG4c10 | ensemble_shared | 1 | 0.470 | 0.370 | 0.460 | 0.490 |
| SG4c10 | ensemble_independent | 0 | 0.130 | 0.080 | 0.080 | 0.070 |
| SG4c10 | ensemble_independent | 0.25 | 0.130 | 0.110 | 0.110 | 0.070 |
| SG4c10 | ensemble_independent | 0.5 | 0.060 | 0.080 | 0.090 | 0.130 |
| SG4c10 | ensemble_independent | 0.75 | 0.060 | 0.060 | 0.120 | 0.030 |
| SG4c10 | ensemble_independent | 0.9 | 0.030 | 0.100 | 0.080 | 0.080 |
| SG4c10 | ensemble_independent | 1 | 0.080 | 0.110 | 0.100 | 0.100 |
| SG4c10 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG4c10 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | posterior | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | posterior | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | posterior | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | posterior | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | posterior | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | posterior | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | ensemble_shared | 0 | 0.390 | 0.300 | 0.370 | 0.460 |
| SG5 | ensemble_shared | 0.25 | 0.340 | 0.450 | 0.420 | 0.490 |
| SG5 | ensemble_shared | 0.5 | 0.370 | 0.390 | 0.450 | 0.480 |
| SG5 | ensemble_shared | 0.75 | 0.430 | 0.430 | 0.420 | 0.480 |
| SG5 | ensemble_shared | 0.9 | 0.500 | 0.470 | 0.390 | 0.450 |
| SG5 | ensemble_shared | 1 | 0.420 | 0.440 | 0.450 | 0.390 |
| SG5 | ensemble_independent | 0 | 0.010 | 0.020 | 0.100 | 0.060 |
| SG5 | ensemble_independent | 0.25 | 0.010 | 0.060 | 0.050 | 0.140 |
| SG5 | ensemble_independent | 0.5 | 0.020 | 0.090 | 0.090 | 0.040 |
| SG5 | ensemble_independent | 0.75 | 0.030 | 0.050 | 0.060 | 0.070 |
| SG5 | ensemble_independent | 0.9 | 0.040 | 0.100 | 0.080 | 0.120 |
| SG5 | ensemble_independent | 1 | 0.010 | 0.080 | 0.080 | 0.080 |
| SG5 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG5 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | posterior | 0 | 0.000 | 0.010 | 0.010 | 0.010 |
| SG6 | posterior | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | posterior | 0.5 | 0.000 | 0.000 | 0.000 | 0.010 |
| SG6 | posterior | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | posterior | 0.9 | 0.010 | 0.000 | 0.000 | 0.010 |
| SG6 | posterior | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | ensemble_shared | 0 | 0.290 | 0.390 | 0.420 | 0.420 |
| SG6 | ensemble_shared | 0.25 | 0.190 | 0.480 | 0.360 | 0.480 |
| SG6 | ensemble_shared | 0.5 | 0.310 | 0.480 | 0.540 | 0.500 |
| SG6 | ensemble_shared | 0.75 | 0.280 | 0.380 | 0.380 | 0.410 |
| SG6 | ensemble_shared | 0.9 | 0.380 | 0.470 | 0.410 | 0.370 |
| SG6 | ensemble_shared | 1 | 0.430 | 0.510 | 0.420 | 0.460 |
| SG6 | ensemble_independent | 0 | 0.010 | 0.060 | 0.100 | 0.060 |
| SG6 | ensemble_independent | 0.25 | 0.010 | 0.070 | 0.090 | 0.100 |
| SG6 | ensemble_independent | 0.5 | 0.000 | 0.080 | 0.060 | 0.100 |
| SG6 | ensemble_independent | 0.75 | 0.060 | 0.080 | 0.090 | 0.030 |
| SG6 | ensemble_independent | 0.9 | 0.030 | 0.080 | 0.060 | 0.090 |
| SG6 | ensemble_independent | 1 | 0.050 | 0.100 | 0.040 | 0.100 |
| SG6 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| SG6 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |

## Failures and numerical exactness

Failed rows: 0 of 84778.
Bounds at delta = 0.05 within 1e-12 of the value range of the truth: 0.
Posterior bounds on the G4 arms equal to the truth: 0.
