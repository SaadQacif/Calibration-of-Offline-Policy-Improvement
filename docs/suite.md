# The calibration suite

The suite is the reusable part of this project. A certification method is written against one
interface, run on the development families or on the held-out arms of the confirmatory study, and
scored against deterministic reference values: its bound-miss
rate, false-improvement rate, power and calibration curve, cell by cell. The datasets,
candidates and reference values are those of the study itself, so a number from the suite can be
read against the study's tables. The module is `offcal.suite`; `scripts/run_suite.py` runs it
from the command line, and `examples/plugin_certifier.py` is a complete example.

## Writing a certifier

A Track A certifier is any object with a `name` and a method

```python
def lower_bounds(self, problem, cert, data, pi_c, deltas, rng) -> np.ndarray: ...
```

that returns, for each nominal level $`\delta`$ in `deltas`, a lower bound $`L_\delta`$ on the
improvement $`\Delta = J(\pi_c) - J(\pi_b)`$ of the candidate $`\pi_c`$ over the behaviour policy
$`\pi_b`$. It certifies at level $`\delta`$ when $`L_\delta > 0`$. `problem` is the known part of
the MDP (`offcal.benchmark.Problem`: states, actions, valid actions, $`\gamma`$, $`H`$,
$`\rho_0`$, $`\pi_b`$, the reward function and the range of one step's reward, but never the
transition kernel); `cert` is the certification half of the dataset and `data` the whole
dataset; all randomness must come from `rng`. A bound of $`-\infty`$ means "no claim" and is
valid. An error, a NaN, a bound of $`+\infty`$ or more than 60 seconds on one dataset counts as a
failure, which the primary analysis treats as no claim and the sensitivity analysis as a
certification that misses (preregistration §8).

The bounds must come back as one number per requested level, in the order of `deltas`; output of
any other shape or type is recorded as a failure of that dataset, and the evaluation goes on. A
valid family of lower bounds should also be nested, the bound at a smaller $`\delta`$ never above
the bound at a larger one. The suite does not count a violation as a failure, because the
preregistration does not, but it marks every row with `nested` and the report counts the rows that
are not, since a violation usually means that each level was computed from independent randomness.

A Track B method, which builds its own policy, has instead
`fit(problem, data, deltas, rng) -> (policy, bounds)`, and is scored on the true improvement of
the policy it returns.

## Running it

```bash
python scripts/run_suite.py examples/plugin_certifier.py:PlugIn --reps 1000 --workers 4 \
    --out plugin_rows.csv --json plugin_report.json
```

or, from Python,

```python
from offcal.suite import evaluate, report
rows = evaluate(MyCertifier(), reps=1000, workers=4)
summary = report(rows)
```

The arguments are checked before anything runs: grid indices must lie in the grid, levels strictly
between 0 and 1 and distinct, and the number of replicates positive and within the problems the
suite version describes, which means at most 1,000 per cell on the held-out arms (G4's draw index
and the 50 draws of G3 and G6 are defined for that many) and at most 50, or a multiple of 50, on
the development families (so that every replicate of F1 maps to one of its 50 draws).

The held-out arms are run the same way, with `--families G2 G3 G4 G4c0.1 G4c10 G5 G6` or
`evaluate(MyCertifier(), families=offcal.suite.HELDOUT)`, for Track A certifiers. One call serves
either the development families or the held-out arms, never both, because they are separate
suites with separate versions.

The default is every cell of F1, F2 and F3: six behaviour mixes
$`\varepsilon \in \{0, 0.25, 0.5, 0.75, 0.9, 1\}`$, four sample sizes
$`n \in \{50, 200, 1000, 5000\}`$, and $`R`$ datasets per cell, so 72,000 datasets at the study's
$`R = 1{,}000`$. Bounds are requested at
$`\delta \in \{0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5\}`$ for the calibration curve.

## Evaluation outputs and statistical diagnostics

The bound-miss rate $`\Pr(L_\delta > \Delta)`$ is the primary number, because a level-$`\delta`$
lower bound promises it is at most $`\delta`$ in every cell whether or not the candidate improves.
The report gives it pooled and per cell with Wilson 95% intervals, the worst cell, and the number
of cells whose Wilson lower bound lies above $`\delta`$. It also gives the false-improvement rate
(certification when $`\Delta \le 10^{-9}`$ times the value range), the share of datasets where the
candidate does not improve, power (certification rate when $`\Delta`$ is at least a tenth of the
value range) and the calibration curve, the miss rate at each $`\delta`$ per family, which for a
calibrated method lies on or below the diagonal. It also records the evaluation itself: the families, the number
of cells, the range of datasets per cell, the number of failures and the number of rows whose
bounds are not nested.

The plug-in example reports the improvement estimated by the maximum-likelihood model as its bound
at every level, so its curve is flat: the same miss rate whatever $`\delta`$ is asked for. That is
what an estimate without a statement of uncertainty looks like on this scale.

## Versions

Every row and every report carries a suite version such as `1-17fcdc0c11ba`. The first part is a
protocol number, raised by hand when the candidate rule, the seeds or the metrics change. The
second part is the first twelve hexadecimal digits of a SHA-256 fingerprint of every number that
defines the problems: the kernel, rewards, start distribution, valid actions, discount and horizon
of every development MDP (all 50 draws of F1), and the behaviour policy of every cell, each rounded
to ten decimals so that the last bits of a floating-point computation do not change it. Two
results with the same version were computed on the same problems, and `report` refuses rows from
more than one version.

The held-out suite's version, such as `1-h54b4e43a200d`, carries an `h` before a fingerprint built
the same way from G2 and G5, the 50 draws of G3 and of G6, and the first draw of every cell of
G4, G4c0.1 and G4c10. G4 draws a fresh MDP for every dataset, so its fingerprint samples each
arm's generator once per cell rather than covering all 72,000 draws; the generator, its seed
stream and the draw index of every dataset are fixed by the frozen runner.

## Reproducing the study's rows

The suite draws each dataset from the study's seed for its family, cell and replicate, so every
method sees the study's datasets. A method's own randomness comes from a stream indexed by its
position in the method list. With `position` set to the position the method has in the study
(`offcal.certifiers.track_a_methods`), `evaluate` reproduces the study's rows for that method
exactly; with the default position 0, deterministic methods still agree exactly and random ones
agree in distribution. On the held-out arms the same holds with the position a method has in
`offcal.confirmatory.ALL_METHODS`, and `tests/test_suite_heldout.py` checks that the suite's rows
equal the confirmatory runner's in every field.

## Scope

The held-out arms are served only with the `preregistration-v1.0` tag present and the frozen
protocol files unchanged since it, as the confirmatory runner requires, so a shallow clone without
tags is refused them. They are the study's test families: a method developed while looking at them
has no unseen families left in this repository. The linear family L1 is not part of suite
version 1. The data sheet in `docs/datasheet.md` describes the families, how they were made
and what they are not suited for.
