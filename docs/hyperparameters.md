# Hyperparameter search on the development families

Section 7.2 of the preregistration fixes how each method's hyperparameters are chosen, using the
development families F1 to F3 only. Methods 1, 2, 4, 5, 6, 7 and 10 have no free parameter: their
sample sizes, splits of $`\delta`$ and priors are fixed in section 5, so each enters the study with
one configuration. The only method with a free parameter is $`\Pi_b`$-SPIBB, whose threshold
$`N_\wedge`$ decides which state-action pairs are trusted. The grid
$`N_\wedge \in \{5, 7, 10, 15, 20, 30, 50, 100\}`$ and a tie-break were written into version 0.9
of the preregistration (commit `7e8f86c`) before the search below was run.

The search covers every development cell, that is the three families, the six values of
$`\varepsilon`$ and the four dataset sizes, with $`R = 200`$ datasets per cell and the paper's
bootstrapping rule ($`N(s, a) < N_\wedge`$), 14,400 datasets in all
(`scripts/tune_spibb.py`, 205 seconds on three cores). SPIBB's claimed lower bound on the
improvement is $`-\zeta`$ from its Theorem 2, scored at $`\delta = 0.05`$.

| $`N_\wedge`$ | bound-miss rate | Wilson upper | power | share with $`J(\pi) < J(\pi_b)`$ | Wilson upper | mean $`J(\pi) - J(\pi_b)`$ |
|---|---|---|---|---|---|---|
| 5 | 0.0000 | 0.0003 | 0.000 | 0.0010 | 0.0017 | 1.6096 |
| 7 | 0.0000 | 0.0003 | 0.000 | 0.0013 | 0.0021 | 1.5734 |
| 10 | 0.0000 | 0.0003 | 0.000 | 0.0028 | 0.0039 | 1.5254 |
| 15 | 0.0000 | 0.0003 | 0.000 | 0.0013 | 0.0021 | 1.4548 |
| 20 | 0.0000 | 0.0003 | 0.000 | 0.0015 | 0.0023 | 1.4015 |
| 30 | 0.0000 | 0.0003 | 0.000 | 0.0015 | 0.0022 | 1.2749 |
| 50 | 0.0000 | 0.0003 | 0.000 | 0.0014 | 0.0021 | 1.1121 |
| 100 | 0.0000 | 0.0003 | 0.000 | 0.0005 | 0.0010 | 0.9435 |

As expected, $`-\zeta`$ is far below zero at every size in the study, so no value of
$`N_\wedge`$ certifies any improvement and all eight have power zero. The main rule therefore does
not separate them, and the preregistered tie-break applies: the highest mean true improvement among
values whose rate of returning a policy worse than the baseline has a Wilson upper bound at most
$`\delta`$. All eight values qualify, and $`N_\wedge = 5`$ has the highest mean improvement, so it is
the value used in the study. The mean improvement falls steadily as $`N_\wedge`$ grows, because a
larger threshold trusts fewer pairs and keeps the returned policy closer to the baseline.

The first run of the search stopped on one dataset where two actions had equal $`Q`$ up to rounding
and policy iteration swapped between them without end. Policy iteration now replaces an action only
by one whose $`Q`$ is higher by more than $`10^{-10}`$ of the $`Q`$ scale (commit `6f2d139`, with a
test), and the search was rerun from the start. The table above is from that rerun.
