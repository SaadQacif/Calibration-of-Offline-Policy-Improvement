# Roadmap

One working session per step. Each session ends with tests passing and a short entry in the
change log of the file it touches. Steps 1 to 7 happen before the preregistration is frozen;
nothing after step 8 can change the design.

| Step | Increment | Done when |
|---|---|---|
| 1 | Scaffold, preregistration draft v0.1, exact-evaluation core | 71 tests pass (done 2026-12-18) |
| 2 | `docs/derivations.md`: prior-averaged calibration of posterior bounds (§9 of the preregistration), written out in full; trajectory sampler with counter-based seeds | Proof reviewed by Saad; sampler's empirical occupancy matches `exact.occupancy` (code done 2026-12-20) |
| 3 | Development families F1 to F3 and the reference-policy rule (bisection on softmax temperature); exact C* for every grid cell | Table of C* per (family, eps) committed as a test fixture |
| 4 | Held-out families G1 to G4, implemented and checked for exact values only. Tic-tac-toe as an MDP against the random opponent must reproduce 0.9948 from the earlier enumeration | Values match; no certification method imported in these tests |
| 5 | Off-policy estimators (IS, per-decision IS, weighted IS, doubly robust) | Unbiasedness tests against exact values on small MDPs |
| 6 | Certification rules, group 1: HCOPE/HCPI t-test and empirical Bernstein on paired differences | Coverage test: on a bandit with known values, FIR at most delta within Wilson CI |
| 7 | Group 2: Dirichlet posterior bound and model-based bootstrap; group 3: ensemble LCB (shared and independent targets), SPIBB, robust baseline regret | Same coverage tests; posterior bound calibrated on prior-matched MDPs |
| 8 | Experiment runner, timing pilot (§7.1), hyperparameter protocol (§7.2); freeze preregistration v1.0 with a git tag | Tag `prereg-v1.0` exists |
| 9 | Development study on F1 to F3 | Figures and per-cell tables committed |
| 10 | Held-out run, once | Every cell and method reported |
| 11 | Continuous-phase addendum (H4), then Minari study | Addendum frozen before any run |
| 12 | Write-up and README results section | Every figure reproducible from one command |
