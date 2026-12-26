# Anchor checks: each method against its published source

The preregistration (v0.6 and earlier) asked every method to reproduce a published number before it
enters the study. Reading the sources showed that this cannot be done for the importance-sampling
and bootstrap methods: none of their published experiments is specified fully enough to rerun.
The rule is therefore replaced (preregistration v0.7) by three checks, applied to every method:

1. **Formula.** The bound the code computes equals the published statement, written out a second
   time in the tests independently of the implementation.
2. **Reference implementation.** Where an independent implementation exists (scipy), the two agree
   on the same data, exactly or within Monte Carlo error.
3. **Known-truth validity.** On a problem whose answer is known exactly, the method's error rate is
   what its published guarantee says it should be (`tests/test_certifiers.py`).

A published number is still reproduced wherever a source makes that possible (SPIBB, when it is
built). Sources were read on 2026-12-26.

| # | Method | Source | What the source allows | Checks passed |
|---|---|---|---|---|
| 1 | HCOPE, Student-t | Thomas, Theocharous and Ghavamzadeh (2015b), *High confidence policy improvement*, ICML, Algorithm 2 | Formula: X̄ − (σ̂/√m) t₁₋δ,ₘ₋₁. Its 4×4 gridworld has a hand-crafted, unpublished initial policy; mountain car and marketing are not specified; curves are given only as plots | Formula (1), scipy's one-sided t interval to 1e-10 (2), rate 0.029 at Δ = 0 over 1,500 datasets (3) |
| 2 | HCOPE, empirical Bernstein with clipping | Thomas, Theocharous and Ghavamzadeh (2015), *High-confidence off-policy evaluation*, AAAI, Theorem 1, Remark 3, Eq. 7 | Formulas, the 1/20 split for choosing c, c ≥ 1. Table 1 uses a mountain car whose reward, policy class and start state are not given; the marketing simulator is proprietary | Theorem 1 and Eq. 7 written out and matched to 1e-12, including the paper's remark that c = b gives Maurer and Pontil (1); never above δ at Δ = 0 (3) |
| 3 | Self-normalised IS bound | Kuzborskij, Vernade, György and Szepesvári (2021), AISTATS, Theorem 1 | The guarantee assumes a one-step (contextual bandit) problem with one-hot 0/1 rewards; the authors call the extension to MDPs future work | **Withdrawn**: no published guarantee covers H-step MDPs, so the study would be testing an extension of its own invention rather than the published method |
| 4 | Percentile bootstrap of the weighted-IS difference | Efron's percentile bootstrap, as used by Thomas et al. (2015b), B = 2,000 | Formula only | scipy's percentile bootstrap within Monte Carlo error (2), rate 0.051 at Δ = 0 (3) |
| 5 | Model-based bootstrap | Hanna, Stone and Niekum (2017), *Bootstrapping with models*, AAMAS | The tabular model rule (an unseen pair moves deterministically to itself) is stated and is the rule used here; its mountain-car discretisation and cliff-world layout are not given | Self-loop rule (1), exact model values (`tests/test_certifiers.py`), rate 0.045 at Δ = 0 (3) |
| 6 | Dirichlet posterior bound | `docs/derivations.md`, Propositions 1 and 2 | Its own theorem | Simulation check of Proposition 2 (`tests/test_posterior.py`) (3); to be rerun at M = 1,999 before the freeze |
| 7 | Ensemble bound | No single published tabular version; ensembles of value estimates with a mean-minus-spread bound are common practice | No published number exists for this construction | Exact model values (1), rate 0.074 at Δ = 0 (3); the independent-target version with many members must agree with method 5's spread (to be added) |
| 8 | SPIBB | Laroche, Trichelair and Tachet des Combes (2019), ICML | Public code and a specified gridworld; a published number should be reproducible | Not built |
| 9 | Robust baseline-regret minimisation | Petrik, Ghavamzadeh and Chow (2016), NeurIPS | To be read | Not built |

Rates at Δ = 0 are from the two-step problem in `tests/test_certifiers.py` at δ = 0.05 with 80
trajectories per dataset.
