# Results of the confirmatory study

Datasets per arm: G2 24000, G3 24000, G4 24000, G4c0.1 24000, G4c10 24000, G5 24000, G6 24000.
Method time: 72.16 CPU-hours; GPU-hours: 0.

## Decisions

| Decision | failures as no claim | failures as misses | verdict |
|---|---|---|---|
| Investigation I | rejected | rejected | **rejected** |
| Investigation I-b, method 12 | supported | supported | **supported** |
| Investigation II-a | supported | supported | **supported** |
| Investigation II-b | supported | supported | **supported** |

## Investigation I: the independent-target ensemble under low coverage

| Family | low-coverage miss rate at 0.05 | class | class, failures as misses | adequate-coverage miss rate |
|---|---|---|---|---|
| G2 | 0.0922 [0.0878, 0.0968] (1476 of 16000) | below | below | 0.0726 [0.0670, 0.0785] (581 of 8000) |
| G3 | 0.0781 [0.0695, 0.0873] (281 of 3600) | below | below | 0.0686 [0.0651, 0.0721] (1399 of 20400) |
| G4 | 0.0897 [0.0826, 0.0972] (535 of 5964) | below | below | 0.0781 [0.0742, 0.0821] (1408 of 18036) |
| G5 | 0.0803 [0.0769, 0.0838] (1927 of 24000) | below | below | no datasets |
| G6 | 0.0671 [0.0635, 0.0709] (1203 of 17920) | below | below | 0.0554 [0.0498, 0.0615] (337 of 6080) |

G3, draw-clustered bootstrap interval of the low-coverage miss rate (descriptive): [0.0688, 0.0870].
G6, draw-clustered bootstrap interval of the low-coverage miss rate (descriptive): [0.0620, 0.0725].

## Investigation I-b: the simulation-calibrated ensemble under low coverage

| Family | method 12 miss rate | class | class, failures as misses | method 7 on the same datasets | power, method 12 | power, method 7 |
|---|---|---|---|---|---|---|
| G2 | 0.0484 [0.0452, 0.0519] (775 of 16000) | below | below | 0.0922 [0.0878, 0.0968] (1476 of 16000) | 0.8364 | 0.9282 |
| G3 | 0.0436 [0.0372, 0.0508] (157 of 3600) | below | below | 0.0781 [0.0695, 0.0873] (281 of 3600) | 0.9847 | 1.0000 |
| G4 | 0.0426 [0.0376, 0.0480] (254 of 5964) | below | below | 0.0897 [0.0826, 0.0972] (535 of 5964) | 0.9237 | 0.9983 |

Every retained method, miss rate and power by coverage (delta = 0.05):

| Family | Method | miss rate, low | power, low | miss rate, adequate | power, adequate |
|---|---|---|---|---|---|
| G2 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G2 | posterior | 0.0037 | 1.0000 | 0.0094 | 1.0000 |
| G2 | ensemble_shared | 0.4793 | 0.9804 | 0.4274 | 1.0000 |
| G2 | ensemble_independent | 0.0922 | 0.9282 | 0.0726 | 1.0000 |
| G2 | robust_model | 0.0000 | 0.2661 | 0.0000 | 0.1250 |
| G2 | ensemble_calibrated | 0.0484 | 0.8364 | -- | -- |
| G3 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G3 | posterior | 0.0014 | 1.0000 | 0.0021 | 1.0000 |
| G3 | ensemble_shared | 0.4586 | 1.0000 | 0.4313 | 1.0000 |
| G3 | ensemble_independent | 0.0781 | 1.0000 | 0.0686 | 0.9999 |
| G3 | robust_model | 0.0000 | 0.4778 | 0.0000 | 0.3900 |
| G3 | ensemble_calibrated | 0.0436 | 0.9847 | -- | -- |
| G4 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4 | posterior | 0.0491 | 1.0000 | 0.0521 | 1.0000 |
| G4 | ensemble_shared | 0.4447 | 0.9995 | 0.4429 | 1.0000 |
| G4 | ensemble_independent | 0.0897 | 0.9983 | 0.0781 | 1.0000 |
| G4 | robust_model | 0.0000 | 0.5895 | 0.0000 | 0.6490 |
| G4 | ensemble_calibrated | 0.0426 | 0.9237 | -- | -- |
| G4c0.1 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4c0.1 | posterior | 0.0300 | 1.0000 | 0.0270 | 1.0000 |
| G4c0.1 | ensemble_shared | 0.4485 | 0.9996 | 0.4422 | 1.0000 |
| G4c0.1 | ensemble_independent | 0.0892 | 0.9989 | 0.0751 | 1.0000 |
| G4c0.1 | robust_model | 0.0000 | 0.6454 | 0.0000 | 0.7043 |
| G4c10 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G4c10 | posterior | 0.0496 | 1.0000 | 0.0555 | 1.0000 |
| G4c10 | ensemble_shared | 0.4507 | 0.9998 | 0.4418 | 1.0000 |
| G4c10 | ensemble_independent | 0.0930 | 0.9966 | 0.0783 | 0.9999 |
| G4c10 | robust_model | 0.0000 | 0.5808 | 0.0000 | 0.6419 |
| G5 | hcope_eb | 0.0000 | 0.0000 | -- | -- |
| G5 | posterior | 0.0284 | 0.5977 | -- | -- |
| G5 | ensemble_shared | 0.3621 | 0.8788 | -- | -- |
| G5 | ensemble_independent | 0.0803 | 0.7621 | -- | -- |
| G5 | robust_model | 0.0000 | 0.0000 | -- | -- |
| G6 | hcope_eb | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| G6 | posterior | 0.0066 | 1.0000 | 0.0058 | 1.0000 |
| G6 | ensemble_shared | 0.4183 | 1.0000 | 0.3840 | 1.0000 |
| G6 | ensemble_independent | 0.0671 | 1.0000 | 0.0554 | 0.9998 |
| G6 | robust_model | 0.0000 | 0.4375 | 0.0000 | 0.3115 |

## Investigation II: the posterior bound, matched and misspecified priors

II-a, G4: 0.0513 [0.0486, 0.0542] (1232 of 24000); equivalence to 0.05 within 0.01: supported.

II-b, G4c0.1: 0.0282 [0.0262, 0.0304] (677 of 24000); at most 0.10: passes (failures as misses: passes).

II-b, G4c10: 0.0541 [0.0513, 0.0570] (1298 of 24000); at most 0.10: passes (failures as misses: passes).

Power, posterior minus hcope_eb on G4 (descriptive): [1.0000, 1.0000].

Power, posterior minus robust_model on G4 (descriptive): [0.3597, 0.3720].

## Miss rate by cell, delta = 0.05

| Arm | Method | eps | n = 50 | n = 200 | n = 1000 | n = 5000 |
|---|---|---|---|---|---|---|
| G2 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | posterior | 0 | 0.000 | 0.000 | 0.000 | 0.015 |
| G2 | posterior | 0.25 | 0.000 | 0.002 | 0.022 | 0.036 |
| G2 | posterior | 0.5 | 0.000 | 0.002 | 0.009 | 0.022 |
| G2 | posterior | 0.75 | 0.000 | 0.000 | 0.001 | 0.020 |
| G2 | posterior | 0.9 | 0.000 | 0.000 | 0.000 | 0.006 |
| G2 | posterior | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | ensemble_shared | 0 | 0.382 | 0.408 | 0.416 | 0.431 |
| G2 | ensemble_shared | 0.25 | 0.420 | 0.430 | 0.462 | 0.470 |
| G2 | ensemble_shared | 0.5 | 0.454 | 0.457 | 0.456 | 0.465 |
| G2 | ensemble_shared | 0.75 | 0.526 | 0.469 | 0.448 | 0.469 |
| G2 | ensemble_shared | 0.9 | 0.487 | 0.485 | 0.474 | 0.483 |
| G2 | ensemble_shared | 1 | 0.492 | 0.557 | 0.476 | 0.470 |
| G2 | ensemble_independent | 0 | 0.060 | 0.064 | 0.079 | 0.090 |
| G2 | ensemble_independent | 0.25 | 0.075 | 0.055 | 0.088 | 0.070 |
| G2 | ensemble_independent | 0.5 | 0.077 | 0.076 | 0.080 | 0.071 |
| G2 | ensemble_independent | 0.75 | 0.089 | 0.070 | 0.062 | 0.086 |
| G2 | ensemble_independent | 0.9 | 0.115 | 0.098 | 0.077 | 0.056 |
| G2 | ensemble_independent | 1 | 0.234 | 0.139 | 0.086 | 0.060 |
| G2 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G2 | ensemble_calibrated | 0 | -- | -- | -- | -- |
| G2 | ensemble_calibrated | 0.25 | -- | -- | -- | -- |
| G2 | ensemble_calibrated | 0.5 | 0.054 | 0.054 | 0.050 | 0.047 |
| G2 | ensemble_calibrated | 0.75 | 0.045 | 0.044 | 0.051 | 0.059 |
| G2 | ensemble_calibrated | 0.9 | 0.041 | 0.038 | 0.040 | 0.029 |
| G2 | ensemble_calibrated | 1 | 0.121 | 0.035 | 0.037 | 0.030 |
| G3 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | posterior | 0 | 0.001 | 0.000 | 0.002 | 0.009 |
| G3 | posterior | 0.25 | 0.003 | 0.001 | 0.000 | 0.004 |
| G3 | posterior | 0.5 | 0.002 | 0.001 | 0.000 | 0.008 |
| G3 | posterior | 0.75 | 0.000 | 0.000 | 0.000 | 0.010 |
| G3 | posterior | 0.9 | 0.000 | 0.000 | 0.000 | 0.001 |
| G3 | posterior | 1 | 0.000 | 0.000 | 0.000 | 0.005 |
| G3 | ensemble_shared | 0 | 0.346 | 0.448 | 0.420 | 0.445 |
| G3 | ensemble_shared | 0.25 | 0.423 | 0.406 | 0.426 | 0.448 |
| G3 | ensemble_shared | 0.5 | 0.428 | 0.420 | 0.447 | 0.466 |
| G3 | ensemble_shared | 0.75 | 0.428 | 0.458 | 0.431 | 0.416 |
| G3 | ensemble_shared | 0.9 | 0.442 | 0.470 | 0.430 | 0.481 |
| G3 | ensemble_shared | 1 | 0.419 | 0.445 | 0.442 | 0.464 |
| G3 | ensemble_independent | 0 | 0.031 | 0.089 | 0.066 | 0.071 |
| G3 | ensemble_independent | 0.25 | 0.058 | 0.065 | 0.066 | 0.081 |
| G3 | ensemble_independent | 0.5 | 0.064 | 0.066 | 0.067 | 0.075 |
| G3 | ensemble_independent | 0.75 | 0.083 | 0.072 | 0.063 | 0.072 |
| G3 | ensemble_independent | 0.9 | 0.069 | 0.082 | 0.071 | 0.076 |
| G3 | ensemble_independent | 1 | 0.061 | 0.071 | 0.086 | 0.075 |
| G3 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G3 | ensemble_calibrated | 0 | -- | -- | -- | -- |
| G3 | ensemble_calibrated | 0.25 | -- | -- | -- | -- |
| G3 | ensemble_calibrated | 0.5 | -- | -- | -- | -- |
| G3 | ensemble_calibrated | 0.75 | 0.060 | 0.020 | 0.050 | 0.050 |
| G3 | ensemble_calibrated | 0.9 | 0.039 | 0.032 | 0.054 | 0.029 |
| G3 | ensemble_calibrated | 1 | 0.035 | 0.048 | 0.044 | 0.058 |
| G4 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | posterior | 0 | 0.045 | 0.051 | 0.059 | 0.049 |
| G4 | posterior | 0.25 | 0.040 | 0.053 | 0.058 | 0.037 |
| G4 | posterior | 0.5 | 0.064 | 0.047 | 0.062 | 0.056 |
| G4 | posterior | 0.75 | 0.059 | 0.045 | 0.052 | 0.052 |
| G4 | posterior | 0.9 | 0.052 | 0.039 | 0.060 | 0.048 |
| G4 | posterior | 1 | 0.051 | 0.049 | 0.047 | 0.057 |
| G4 | ensemble_shared | 0 | 0.467 | 0.439 | 0.438 | 0.433 |
| G4 | ensemble_shared | 0.25 | 0.422 | 0.448 | 0.448 | 0.438 |
| G4 | ensemble_shared | 0.5 | 0.456 | 0.464 | 0.462 | 0.438 |
| G4 | ensemble_shared | 0.75 | 0.444 | 0.437 | 0.438 | 0.449 |
| G4 | ensemble_shared | 0.9 | 0.436 | 0.425 | 0.431 | 0.448 |
| G4 | ensemble_shared | 1 | 0.447 | 0.422 | 0.443 | 0.467 |
| G4 | ensemble_independent | 0 | 0.130 | 0.096 | 0.085 | 0.078 |
| G4 | ensemble_independent | 0.25 | 0.055 | 0.075 | 0.092 | 0.067 |
| G4 | ensemble_independent | 0.5 | 0.095 | 0.082 | 0.078 | 0.082 |
| G4 | ensemble_independent | 0.75 | 0.078 | 0.071 | 0.082 | 0.080 |
| G4 | ensemble_independent | 0.9 | 0.094 | 0.065 | 0.085 | 0.077 |
| G4 | ensemble_independent | 1 | 0.082 | 0.062 | 0.070 | 0.082 |
| G4 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4 | ensemble_calibrated | 0 | 0.042 | 0.041 | 0.058 | 0.040 |
| G4 | ensemble_calibrated | 0.25 | 0.040 | 0.042 | 0.038 | 0.032 |
| G4 | ensemble_calibrated | 0.5 | 0.000 | -- | 0.000 | 0.000 |
| G4 | ensemble_calibrated | 0.75 | -- | -- | -- | -- |
| G4 | ensemble_calibrated | 0.9 | -- | -- | -- | -- |
| G4 | ensemble_calibrated | 1 | -- | -- | -- | -- |
| G4c0.1 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | posterior | 0 | 0.038 | 0.040 | 0.039 | 0.041 |
| G4c0.1 | posterior | 0.25 | 0.035 | 0.034 | 0.026 | 0.033 |
| G4c0.1 | posterior | 0.5 | 0.022 | 0.030 | 0.014 | 0.022 |
| G4c0.1 | posterior | 0.75 | 0.028 | 0.020 | 0.025 | 0.037 |
| G4c0.1 | posterior | 0.9 | 0.020 | 0.021 | 0.022 | 0.037 |
| G4c0.1 | posterior | 1 | 0.027 | 0.023 | 0.013 | 0.030 |
| G4c0.1 | ensemble_shared | 0 | 0.446 | 0.428 | 0.456 | 0.415 |
| G4c0.1 | ensemble_shared | 0.25 | 0.453 | 0.467 | 0.459 | 0.430 |
| G4c0.1 | ensemble_shared | 0.5 | 0.448 | 0.443 | 0.442 | 0.457 |
| G4c0.1 | ensemble_shared | 0.75 | 0.451 | 0.450 | 0.474 | 0.415 |
| G4c0.1 | ensemble_shared | 0.9 | 0.432 | 0.435 | 0.456 | 0.456 |
| G4c0.1 | ensemble_shared | 1 | 0.429 | 0.444 | 0.435 | 0.454 |
| G4c0.1 | ensemble_independent | 0 | 0.132 | 0.095 | 0.087 | 0.092 |
| G4c0.1 | ensemble_independent | 0.25 | 0.075 | 0.082 | 0.069 | 0.075 |
| G4c0.1 | ensemble_independent | 0.5 | 0.072 | 0.077 | 0.066 | 0.080 |
| G4c0.1 | ensemble_independent | 0.75 | 0.078 | 0.076 | 0.087 | 0.078 |
| G4c0.1 | ensemble_independent | 0.9 | 0.073 | 0.087 | 0.063 | 0.082 |
| G4c0.1 | ensemble_independent | 1 | 0.085 | 0.072 | 0.075 | 0.082 |
| G4c0.1 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c0.1 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | posterior | 0 | 0.038 | 0.047 | 0.048 | 0.053 |
| G4c10 | posterior | 0.25 | 0.048 | 0.076 | 0.059 | 0.058 |
| G4c10 | posterior | 0.5 | 0.054 | 0.065 | 0.047 | 0.052 |
| G4c10 | posterior | 0.75 | 0.053 | 0.058 | 0.056 | 0.044 |
| G4c10 | posterior | 0.9 | 0.059 | 0.060 | 0.046 | 0.060 |
| G4c10 | posterior | 1 | 0.069 | 0.040 | 0.054 | 0.054 |
| G4c10 | ensemble_shared | 0 | 0.473 | 0.478 | 0.456 | 0.437 |
| G4c10 | ensemble_shared | 0.25 | 0.455 | 0.471 | 0.446 | 0.424 |
| G4c10 | ensemble_shared | 0.5 | 0.421 | 0.436 | 0.434 | 0.428 |
| G4c10 | ensemble_shared | 0.75 | 0.417 | 0.436 | 0.441 | 0.442 |
| G4c10 | ensemble_shared | 0.9 | 0.460 | 0.446 | 0.420 | 0.446 |
| G4c10 | ensemble_shared | 1 | 0.453 | 0.431 | 0.451 | 0.453 |
| G4c10 | ensemble_independent | 0 | 0.120 | 0.116 | 0.096 | 0.073 |
| G4c10 | ensemble_independent | 0.25 | 0.090 | 0.091 | 0.070 | 0.068 |
| G4c10 | ensemble_independent | 0.5 | 0.062 | 0.086 | 0.081 | 0.080 |
| G4c10 | ensemble_independent | 0.75 | 0.084 | 0.084 | 0.078 | 0.075 |
| G4c10 | ensemble_independent | 0.9 | 0.080 | 0.062 | 0.058 | 0.069 |
| G4c10 | ensemble_independent | 1 | 0.090 | 0.075 | 0.095 | 0.082 |
| G4c10 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G4c10 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | posterior | 0 | 0.279 | 0.071 | 0.001 | 0.000 |
| G5 | posterior | 0.25 | 0.058 | 0.000 | 0.000 | 0.000 |
| G5 | posterior | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | posterior | 0.75 | 0.049 | 0.000 | 0.000 | 0.000 |
| G5 | posterior | 0.9 | 0.165 | 0.035 | 0.000 | 0.000 |
| G5 | posterior | 1 | 0.017 | 0.001 | 0.005 | 0.000 |
| G5 | ensemble_shared | 0 | 0.172 | 0.244 | 0.269 | 0.385 |
| G5 | ensemble_shared | 0.25 | 0.206 | 0.389 | 0.429 | 0.425 |
| G5 | ensemble_shared | 0.5 | 0.267 | 0.412 | 0.444 | 0.460 |
| G5 | ensemble_shared | 0.75 | 0.135 | 0.387 | 0.456 | 0.481 |
| G5 | ensemble_shared | 0.9 | 0.377 | 0.168 | 0.478 | 0.485 |
| G5 | ensemble_shared | 1 | 0.556 | 0.262 | 0.292 | 0.512 |
| G5 | ensemble_independent | 0 | 0.007 | 0.020 | 0.041 | 0.051 |
| G5 | ensemble_independent | 0.25 | 0.014 | 0.056 | 0.072 | 0.064 |
| G5 | ensemble_independent | 0.5 | 0.014 | 0.040 | 0.079 | 0.079 |
| G5 | ensemble_independent | 0.75 | 0.012 | 0.046 | 0.079 | 0.080 |
| G5 | ensemble_independent | 0.9 | 0.231 | 0.010 | 0.072 | 0.094 |
| G5 | ensemble_independent | 1 | 0.492 | 0.155 | 0.021 | 0.098 |
| G5 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G5 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | hcope_eb | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | hcope_eb | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | hcope_eb | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | hcope_eb | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | hcope_eb | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | hcope_eb | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | posterior | 0 | 0.003 | 0.002 | 0.007 | 0.006 |
| G6 | posterior | 0.25 | 0.000 | 0.000 | 0.001 | 0.002 |
| G6 | posterior | 0.5 | 0.000 | 0.000 | 0.009 | 0.005 |
| G6 | posterior | 0.75 | 0.002 | 0.004 | 0.019 | 0.015 |
| G6 | posterior | 0.9 | 0.001 | 0.002 | 0.020 | 0.017 |
| G6 | posterior | 1 | 0.000 | 0.003 | 0.018 | 0.017 |
| G6 | ensemble_shared | 0 | 0.256 | 0.350 | 0.426 | 0.416 |
| G6 | ensemble_shared | 0.25 | 0.296 | 0.421 | 0.427 | 0.473 |
| G6 | ensemble_shared | 0.5 | 0.287 | 0.447 | 0.437 | 0.439 |
| G6 | ensemble_shared | 0.75 | 0.322 | 0.453 | 0.465 | 0.452 |
| G6 | ensemble_shared | 0.9 | 0.338 | 0.473 | 0.460 | 0.460 |
| G6 | ensemble_shared | 1 | 0.369 | 0.457 | 0.458 | 0.449 |
| G6 | ensemble_independent | 0 | 0.011 | 0.049 | 0.080 | 0.062 |
| G6 | ensemble_independent | 0.25 | 0.015 | 0.067 | 0.053 | 0.079 |
| G6 | ensemble_independent | 0.5 | 0.022 | 0.087 | 0.063 | 0.081 |
| G6 | ensemble_independent | 0.75 | 0.022 | 0.085 | 0.085 | 0.077 |
| G6 | ensemble_independent | 0.9 | 0.033 | 0.100 | 0.086 | 0.080 |
| G6 | ensemble_independent | 1 | 0.037 | 0.100 | 0.087 | 0.079 |
| G6 | robust_model | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | robust_model | 0.25 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | robust_model | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | robust_model | 0.75 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | robust_model | 0.9 | 0.000 | 0.000 | 0.000 | 0.000 |
| G6 | robust_model | 1 | 0.000 | 0.000 | 0.000 | 0.000 |

## Failures and numerical exactness

Failed rows: 0 of 865564.
Bounds at delta = 0.05 within 1e-12 of the value range of the truth: 24.
Posterior bounds on the G4 arms equal to the truth: 0.
