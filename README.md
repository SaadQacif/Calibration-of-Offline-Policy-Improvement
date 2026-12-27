# Calibration of Offline Policy Improvement

**When an offline RL method says "this new policy is better, with confidence $`1 - \delta`$", how often is it wrong?**

Offline RL and safe-policy-improvement methods attach confidence statements to the policies they
return. Those statements are almost never checked against the truth, because in the benchmarks
people use the true value of a policy is only known approximately. This project checks them in
finite MDPs where every policy value is computed **exactly**, and measures, for each family of
methods, the rate of false improvement claims as a function of data coverage and sample size.

> **Status: early, work in progress.** The study is preregistered before any method is run on
> study data. The preregistration is currently a **draft** (`PREREGISTRATION.md`) and is not yet
> frozen. The only results so far are an exploratory pilot on development families
> (`docs/pilot.md`); nothing in this repository should be read as a confirmatory finding.

## What is here so far

| Path | Contents |
|---|---|
| `PREREGISTRATION.md` | Questions, hypotheses, metrics, design, analysis plan and decision rules (draft) |
| `src/offcal/` | Exact-evaluation core (`mdp`, `exact`, sparse storage in `sparse`), development MDP families (`families`), held-out families (`heldout`, `tictactoe`; exact values and coverage only), reference policies and coverage (`coverage`), seeded datasets (`data`), off-policy estimators (`ope`), the certifier interface (`benchmark`), certification methods (`certifiers`, `posterior`, `trackb`), environments rebuilt from published papers for anchor checks (`anchors`), experiment runner (`runner`) |
| `docs/derivations.md` | Proofs: calibration of posterior bounds, including the finite-sample order-statistic rule |
| `tests/` | Exact values checked against rational arithmetic, brute force, an independent solver and simulation; formal goodness-of-fit tests for the sampler; a simulation check of the main proposition |
| `scripts/` | Reproduces the numbers quoted in the preregistration and in `docs/benchmarks.md` |
| `docs/anchors.md` | Each method checked against its published source |
| `docs/hyperparameters.md` | The preregistered hyperparameter search on the development families |
| `docs/pilot.md` | Development-family pilot (exploratory): design check and bound-miss rates of the Track A methods |
| `docs/ROADMAP.md` | Planned increments, in order; the end product is a benchmark article |

## Reproducing

```bash
python -m pip install -e ".[dev]"
pytest
```

## Ground rules for this repository

Every number the study reports about a policy's value is computed exactly, by linear algebra or
backward induction, and never estimated. No certification method is run on a held-out MDP family
before the preregistration is frozen and dated. Every method gets the same datasets and the same
hyperparameter-search budget. Negative and null results are reported in full. No data are
committed; everything is regenerated from code and recorded seeds.

## Licence

MIT (see `LICENSE`).
