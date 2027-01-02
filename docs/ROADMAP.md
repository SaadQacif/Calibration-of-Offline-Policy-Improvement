# Roadmap

One working session per step. Each step ends with tests passing and its "done when" check met.

**Research deliverables: a statistical calibration study and a reusable evaluation framework.**
The main result is the preregistered confirmatory study
(protocol v1.0, Investigations I and II), which replaced the draft hypotheses H1 to H3 as
`docs/SCOPE_REFINEMENT.md` explains. Its reusable part is the benchmark itself: the MDP families with exact values, one
interface that every certification method plugs into, and the report of false-improvement rate,
power and calibration curves against exact truth (step 15). The write-up (step 17) is aimed at a
datasets-and-benchmarks venue. Framing the work this way changes nothing in the preregistered
design; it changes how the code is organised: the certifier interface is defined in step 7, and
every method in steps 7 and 8 is written against it, so step 15 documents an interface that the
study itself used.
Steps 1 to 9, and step 10, happen before the preregistration is frozen. Step 10 was moved
before the freeze on 2026-12-27, so any later design change is made with its results in view and
is marked so in the preregistration's change log. Theory steps (T) run alongside the code once their inputs exist.

## Before the freeze

| Step | Increment | Done when |
|---|---|---|
| 1 | Scaffold, preregistration draft, exact-evaluation core | Done 2026-12-18 |
| 2 | Posterior calibration proof (`docs/derivations.md`); seeded trajectory sampler | Done 2026-12-20, then strengthened: rank lemma, data-split corollary, simulation check, formal sampler tests, rational-arithmetic tests; proof awaiting review |
| 3 | Sparse transition storage and batched exact evaluation (many policies or many posterior MDPs in one call) | Done 2026-12-22: tic-tac-toe 1.7 ms and 0.85 MB; batched equals the loop to 1e-12 (`docs/benchmarks.md`) |
| 4 | Development families F1 to F3; reference-policy rule (bisection on softmax temperature); exact C* for every (family, eps) | Done 2026-12-22: table in `tests/fixtures/coverage_table.json`; eps grid moved to where C* varies (preregistration v0.4) |
| 5 | Held-out families: G1 to G4 plus two more, so H1 is decided on six families instead of three (preregistration updated to match); exact values only. Tic-tac-toe reproduces the ttt_research values | Done 2026-12-23: G1 to G7 built and tested (tic-tac-toe matches exact fractions and ttt_research); held-out coverage in `tests/fixtures/heldout_coverage.json`; G4 cannot reach low coverage and serves H2 only, G7 (pipe network, specified in preregistration v0.5 first) takes its place in H1; no held-out file imports certification code |
| 6 | Off-policy estimators (IS, per-decision IS, weighted IS, doubly robust) | Done 2026-12-25: `offcal.ope`; unbiasedness checked exactly by enumerating every trajectory (to 1e-12), plus an effective-sample-size diagnostic |
| 7 | Certifier interface (data and candidate in, lower bound on Δ out); certification group 1: HCOPE/HCPI (t-test, empirical Bernstein). Each method reproduces a published number before it is used | Anchor checks recorded in `docs/anchors.md`; error rate ≤ δ on a problem with known values. Done 2026-12-26: interface and both HCOPE variants built and checked against their published formulas and scipy; method 3 withdrawn because no published experiment can be rerun and its guarantee covers one-step problems only |
| 8 | Group 2: Dirichlet posterior bound and model-based bootstrap; group 3: ensemble LCB (shared and independent targets), SPIBB, robust baseline regret; each with its anchor reproduction | Proposition 2 check rerun at study settings (M = 1,999); all anchor checks recorded. Done 2026-12-27: every method built and checked (`docs/anchors.md`); robust baseline regret withdrawn for a robust-model bound (preregistration v0.9); SPIBB's gridworld benchmark rerun; Proposition 2 rerun at M = 1,999; SPIBB's threshold chosen on the development families (`docs/hyperparameters.md`) |
| 9 | Experiment runner, timing pilot, hyperparameter protocol; freeze the preregistration (v1.0, git tag) | Done 2026-12-31: runner and pilot (`docs/pilot.md`), hyperparameter protocol (`docs/hyperparameters.md`), and the confirmatory protocol frozen as v1.0 under the tag `preregistration-v1.0` at commit `bb1a67a` |
| 10 | Development study on F1 to F3, every method, R = 1,000 (moved before the freeze on 2026-12-27) | Per-cell tables committed and the T2 prediction (`docs/derivations.md` §3.3) scored. Done 2026-12-27 (`docs/development_study.md`): 72,000 datasets, no failures; statements S1, S3 and S4 hold and S2 fails |

## Theory (alongside steps 4 to 12)

| Step | Result | Done when |
|---|---|---|
| T1 | Selection bias: the FIR of a pointwise-valid bound applied to a candidate chosen on the same data, exactly in the tabular case, with a lower bound that grows with the number of near-optimal candidates | Proof in `docs/derivations.md`, checked against exact enumeration. Done 2026-12-27: Proposition 3 and Corollary 3 (`docs/derivations.md` §2), checked exactly in `tests/test_selection.py` |
| T2 | Ensemble LCB: how FIR scales with coverage C* and with the correlation of ensemble errors | Prediction written down before the development study, compared with it afterwards. Prediction pushed 2026-12-27 (`docs/derivations.md` §3, Proposition 4), before any development-study run; scored the same day (`docs/development_study.md`): S1, S3 and S4 hold, S2 fails, because the ensemble's error and spread are correlated on F2 and F3 |
| T3 | Posterior bound under a misspecified prior: a bound on FIR when the true transition concentration differs from the assumed one | Proof, compared with H2's misspecification arm. Done 2026-12-27: Proposition 5 (`docs/derivations.md` §4), checked by simulation; the comparison with H2 follows the held-out run |

## After the freeze

| Step | Increment | Done when |
|---|---|---|
| 11 | Held-out run, once | Every cell and method reported. Done 2027-01-01 (`docs/confirmatory_study.md`, `results/confirmatory.md`): 168,000 datasets on G2 to G6 and the two misspecified arms, no failures; Investigation I rejected, I-b, II-a and II-b supported |
| 12 | Constructive methods: selection-corrected certificates and simulation-calibrated δ (parametric double bootstrap); development families first, held-out once | Power and FIR compared with data splitting. Development families done 2026-12-29 (`docs/extensions.md`): method 11 never misses and certifies more than method 10 on F1 and F3, with a worse policy; method 12 lowers the ensemble's miss rate to 0.046, 0.072 and 0.068 on F1, F2 and F3, at a cost in certification on F2 and F3. The ablations of §6 are in the same document. Method 12 ran once on the low-coverage datasets of G2, G3 and G4 in the confirmatory study (Investigation I-b); method 11 is not part of the confirmatory protocol and was not run on held-out families |
| 13 | Linear MDPs with known features: exact values with function-approximation certifiers (FQE-style), between the tabular and continuous phases | Exact values tested; same FIR report as the tabular study  Done 2026-12-30 (`docs/linear_family.md`): 24,000 datasets of L1; bootstrapped linear FQE is calibrated at every level and sample size, while the posterior method, calibrated on F1 to F3, misses in 11.2% of datasets. |
| 14 | Continuous-phase addendum (H4), then the Minari study | Addendum frozen before any run. Outside the confirmatory scope (`docs/SCOPE_REFINEMENT.md`); not started |
| 15 | Reusable calibration benchmark: plug in a certifier, get FIR, power and calibration curves against exact truth; versioned family specifications (a change to any family changes the suite version); a datasheet for the suite | Documented API with an example certifier; the suite version is recorded in every result file. Done 2026-12-27 on the development families: `offcal.suite`, `docs/suite.md`, `docs/datasheet.md`, `examples/plugin_certifier.py`. The held-out arms joined on 2027-01-01 as a second suite with its own version, whose rows equal the confirmatory runner's |
| 16 | One-command reproduction: pinned environment, `make reproduce` from seeds to every figure, hashed result files, property-based tests for the exact core | A clean machine reproduces every figure. Done 2026-12-27: `Makefile`, `requirements-lock.txt`, `results/MANIFEST.sha256` with canonical digests, figures without dates; a small study run pinned by digest reproduces in CI on another machine |
| 17 | Research manuscript and reproducibility documentation | Every figure reproducible from one command. Paper in `paper/main.pdf`, its numbers, tables and figures computed by `make paper` from the raw results: development study, scored prediction, extensions, ablations, the linear family and, since 2027-01-01, the confirmatory study |
