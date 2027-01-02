# Calibration of Offline Policy Improvement

**Under what conditions are offline policy-improvement confidence bounds statistically calibrated?**

Offline RL and safe-policy-improvement methods attach confidence statements to the policies they
return: "this policy improves on the behaviour policy, with confidence $`1 - \delta`$". Checking
such a statement empirically requires the true improvement. In conventional offline
reinforcement-learning benchmarks the true value of a policy is itself estimated, from further
simulation or held-out returns, and the error of that estimate can be as large as the
miscalibration to be detected. This framework evaluates the statistical calibration of such bounds
in finite MDPs where every policy value is computed by deterministic dynamic programming with a
bounded rounding error, and measures for each method the probability that its lower bound on the
improvement exceeds the true improvement (the bound-miss rate, which a level-$`\delta`$ bound
guarantees to be at most $`\delta`$), as a function of data coverage and sample size.

> **Status.** The confirmatory study preregistered as v1.0 (`PREREGISTRATION.md`, tag
> `preregistration-v1.0`) has been run on five held-out families (river swim, sparse random MDPs,
> Dirichlet MDPs drawn from the posterior's prior, a two-room gridworld and larger sparse MDPs) and
> two misspecified-prior arms, and is documented in `docs/confirmatory_study.md`.
> `docs/SCOPE_REFINEMENT.md` explains how the protocol was refined from the earlier draft, which is
> kept in `docs/archive/`. The development study on the families F1 to F3 and the linear family L1
> is documented in `docs/development_study.md` and `docs/linear_family.md`.

## Confirmatory results

On 168,000 held-out datasets at $`\delta = 0.05`$, with 865,564 method results and no recorded
computational failures, the confirmatory investigation yielded four prespecified statistical
decisions. The ensemble with independent bootstrap targets missed above the nominal 0.05 but below
the tolerance of 0.10 on the low-coverage datasets of all five families (from 0.067 on G6 to 0.092
on G2), so the hypothesis that it exceeds 0.10 there is rejected. Simulation-based calibration of
that ensemble brought its observed low-coverage miss rate to 0.043 to 0.048 on G2, G3 and G4,
within the tolerance, at a loss of 0.015 to 0.092 in power; its interval lies wholly below 0.05
only on G4, and the method has no finite-sample guarantee. The Dirichlet posterior bound missed in
0.0513 [0.0486, 0.0542] of datasets drawn from its own prior, equivalent to its theoretical rate of
0.05, which holds on average over that prior rather than for each fixed MDP. It stayed within the
tolerance when the true Dirichlet concentration was a tenth of the assumed one (0.028) and when it
was ten times the assumed one (0.054). The run took 72 CPU-hours of method time and no GPU time;
`results/confirmatory.md` has every rate with its interval. Post hoc analyses
(`results/posthoc.md`), labelled as such, confirm both ensemble verdicts with a partial-conjunction
test that is valid when the families' rates differ, and show that on these families most misses
overstate a real improvement rather than certify a policy that does not improve. A prespecified
subset of 42 confirmatory datasets is recomputed from its seeds in continuous integration and
matches the recorded rows.

![Confirmatory decisions](docs/figures/confirmatory.svg)

## Development-phase investigations (exploratory)

On 72,000 datasets from three development families, at $`\delta = 0.05`$: the two HCOPE variants,
the weighted-importance bootstrap and a robust-model bound kept their miss rates below 0.05 but
rarely certified at a 50-step horizon; the model-based bootstrap and an ensemble of ten bootstrap
models certified in 90% of datasets or more and missed above 0.05 in 30 and 66 of the 72 cells; an
ensemble whose members share bootstrap targets missed in 41% to 46% of datasets; and a Dirichlet
posterior bound, whose guarantee holds on average over its prior, missed below 0.05 in 71 of 72
cells. A closed-form expression for the ensemble's miss rate (Proposition 4), committed before the
study, correctly predicted the direction of the investigated effects and did not satisfy the
prespecified cell-level accuracy criterion where an ensemble's error and its spread are correlated.
On the linear family L1 (24,000 datasets, `docs/linear_family.md`), bootstrapped linear fitted-Q
evaluation, which uses the known features, missed at the nominal rate at every level and sample
size, and the posterior bound missed in 11.2% of datasets.

![Calibration curves](docs/figures/calibration.svg)

## Repository organization

| Path | Contents |
|---|---|
| `PREREGISTRATION.md` | The confirmatory protocol v1.0: question, arms, methods, decision rules with their operating characteristics, inference, execution |
| `docs/confirmatory_study.md`, `results/confirmatory.md` | Results of the confirmatory study: the four decisions, every miss rate and power with its interval, execution and checks |
| `results/posthoc.md`, `scripts/posthoc_analyses.py` | Post hoc analyses of the confirmatory results: partial-conjunction reanalysis, decision-level metrics, calibration at four levels, paired comparisons, heterogeneity, the measured ensemble spread |
| `results/numerical_verification.md`, `results/independent_recomputation.md`, `results/confirmatory_provenance.md` | Rounding bound on every recorded decision with rational recomputation near thresholds; an independent recomputation of every confirmatory count, interval and verdict; the execution record of the 42 result files |
| `docs/SCOPE_REFINEMENT.md`, `docs/archive/` | How the confirmatory programme was refined, and the earlier draft v0.18 under which the development study ran |
| `docs/derivations.md` | Proofs: calibration of the posterior bound (exact at finite $`M`$), selection bias, the ensemble's miss rate, the posterior under a misspecified prior, the facts the confirmatory rules rely on; each with a numerical check, and a table from each statement to its code and tests |
| `docs/development_study.md` | The development study: tables, figures, the scored theory prediction and its diagnostics |
| `docs/extensions.md` | The ablations and the two exploratory certifiers (uniform robust, simulation-calibrated ensemble) on the development families |
| `docs/linear_family.md` | The linear family L1 with known features, including bootstrapped linear fitted-Q evaluation |
| `docs/suite.md`, `docs/datasheet.md` | The reusable calibration suite: plug in a certifier, get miss rate, power and calibration curves against deterministic reference values; its data sheet |
| `docs/anchors.md` | Each method checked against its published source |
| `docs/pilot.md`, `docs/hyperparameters.md`, `docs/benchmarks.md` | Timing pilot, the hyperparameter search, speed of the evaluation core |
| `src/offcal/` | Deterministic evaluation core (`mdp`, `exact`, `sparse`), families (`families`, `heldout`, `tictactoe`, `linear`), coverage and reference policies (`coverage`), seeded datasets (`data`), off-policy estimators (`ope`), certifier interface (`benchmark`), methods (`certifiers`, `posterior`, `trackb`, `constructive`, `linear`), runners (`runner`, `confirmatory`), suite (`suite`), theory and prediction scoring (`theory`, `predictions`), result digests (`reproduce`) |
| `tests/` | Exact values against rational arithmetic, brute force and an independent solver; sampler goodness-of-fit tests; method checks; a pinned digest of a small study run |
| `scripts/` | Every number, table and figure; `run_suite.py` runs a new certifier on the suite |
| `examples/` | A complete example certifier |
| `kaggle/` | An optional, archived notebook that reruns the development parts on a GPU |

## Reproducing

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
make verify                 # lint, types, tests and the frozen-protocol check (minutes)
make reproduce-tables       # every table, figure and number of the paper from the raw results in
                            # results/raw, with no simulation (minutes), checked against the manifest
make verify-confirmatory    # every confirmatory part's marker and execution commit
make reproduce-dev          # the development results from their seeds (main study about 2.5 hours
                            # on 4 cores; with the linear family, ablations and extensions about 30)
make reproduce-confirmatory # the confirmatory study under the frozen protocol (72 CPU-hours); verify
                            # it with make compare-reproduction ORIGINAL=<archived original files>
make reproduce              # all of the above from the seeds
```

Raw results are not committed. `results/MANIFEST.sha256` holds canonical digests of the raw files
(timings dropped, nine significant digits), so a regenerated run, or a downloaded copy of the raw
results placed in `results/raw`, can be checked against the one reported here. The development
parts can also be rerun on a GPU in a Kaggle notebook, from the repository uploaded as a
private dataset, resuming across sessions: see `kaggle/README.md`.

## Experimental protocol and reporting standards

Every policy value the study reports is a deterministic reference computation, by linear algebra
or backward induction, never a Monte Carlo estimate. Its rounding error is bounded a priori (at
most $`1.7 \times 10^{-12}`$ on every held-out family), the core is checked against rational
arithmetic, and every confirmatory decision that lies near a threshold is recomputed in rational
arithmetic (`results/numerical_verification.md`); no miss changes. No certification method was run on a held-out
MDP family before the preregistration was frozen and tagged. Within a study, the methods compared
on a dataset see the same data and have the same hyperparameter-search budget; method 12 in the
confirmatory study runs only on its prespecified low-coverage subset. Negative and null results are reported in full. Analyses chosen
after seeing results are labelled as such. No data are committed; everything is regenerated from
code and recorded seeds.

## Licence

Apache License 2.0 (see `LICENSE` and `NOTICE`). The SPIBB gridworld fixture in
`tests/fixtures/spibb_gridworld/` is derived from third-party code and keeps its MIT licence.
