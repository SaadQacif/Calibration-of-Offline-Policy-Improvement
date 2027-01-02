# Reproduction (roadmap step 16), from the cheapest check to the full rerun.
#   make verify            lint, types, tests and the frozen-protocol check (minutes)
#   make verify-protocol   the freeze tag exists and no file that can change a result differs
#                          from it; fails if not
#   make verify-confirmatory  the same, plus every confirmatory part's marker and execution
#                          revision (needs the raw confirmatory results in results/raw)
#   make verify-artifacts  every raw result, table and figure against results/MANIFEST.sha256
#   make reproduce-tables  every table and figure and every number of the paper from the raw
#                          results already in results/raw, with no simulation (minutes), then
#                          verify-artifacts
#   make reproduce-dev     every development result from its seeds: the main study on F1 to F3
#                          (about 2.5 hours on 4 cores), the linear family, the ablations, methods
#                          11 and 12, the L1 prior check, and their tables and figures (about 30
#                          hours on 4 cores in all)
#   make rehearse-confirmatory  the confirmatory pipeline on stand-ins (about 50 minutes on 4 cores)
#   make reproduce-confirmatory  the confirmatory study (only under the preregistration-v1.0 tag;
#                          72 CPU-hours of method time), its report and figure
#   make reproduce         everything above from the seeds, then verify-artifacts
# The repository holds the paper as paper/main.pdf. Its LaTeX sources are kept elsewhere;
# tests/test_paper.py compares the numbers in the PDF with the computed ones.
# WORKERS sets the number of processes.

PY ?= python
WORKERS ?= 4
RAW := results/raw
export PYTHONPATH := src
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

DEV := $(RAW)/dev_F1.csv $(RAW)/dev_F3.csv $(foreach e,0 1 2 3 4 5,$(RAW)/dev_F2_e$(e).csv)
FIGS := docs/figures/calibration.svg docs/figures/miss_vs_coverage.svg docs/figures/t2_prediction.svg
TABLES := results/dev_tables.md results/t2_score.md results/t2_diagnostics.md
# exploratory parts (preregistration §5a and §6), run resumably by scripts/run_parts.py
ABL := $(foreach a,noise alpha0.1 alpha10 reuse gamma0.8 gamma0.95,$(foreach f,F1 F2 F3,$(RAW)/abl_$(a)_$(f).csv))
EXT := $(foreach f,F1 F2 F3,$(RAW)/ext_robust_uniform_$(f).csv) \
       $(foreach f,F1 F2 F3 L1,$(RAW)/ext_ensemble_calibrated_$(f).csv)
EXT_TABLES := results/ablations.md results/extensions.md
# the stand-in rehearsal of the confirmatory pipeline (PREREGISTRATION.md v1.0, §8)
CONF := $(foreach a,G2 G3 G4 G4c0.1 G4c10 G5 G6,$(foreach e,0 1 2 3 4 5,$(RAW)/conf_$(a)_e$(e).csv))
REH := $(foreach a,SG2 SG3 SG4 SG4c0.1 SG4c10 SG5 SG6,$(foreach e,0 1 2 3 4 5,$(RAW)/rehearsal/conf_$(a)_e$(e).csv))
# the linear family L1 (preregistration §5a), one part per behaviour mix
L1 := $(foreach e,0 1 2 3 4 5,$(RAW)/dev_L1_e$(e).csv)

.PHONY: reproduce reproduce-dev reproduce-paper reproduce-tables verify verify-artifacts test \
	study tables figures paper manifest check clean-raw extensions rehearse-confirmatory \
	verify-protocol verify-confirmatory reproduce-confirmatory confirmatory-tables \
	provenance-record compare-reproduction

reproduce: test reproduce-dev rehearse-confirmatory reproduce-confirmatory reproduce-paper \
	verify-artifacts

verify: test verify-protocol

# tables, figures and the paper's numbers from the raw results already present; stops before any
# simulation if a raw file is missing
RAWFILES := $(DEV) $(ABL) $(EXT) $(L1) $(CONF) $(REH) $(RAW)/diag_l1_prior.csv \
	$(RAW)/diag_posterior_399.csv $(RAW)/ext_ensemble_calibrated_L1.retimed.csv
reproduce-tables:
	@missing="$(filter-out $(wildcard $(RAWFILES)),$(RAWFILES))"; \
	if [ -n "$$missing" ]; then echo "missing raw files: $$missing"; exit 1; fi
	$(PY) scripts/dev_report.py $(DEV) > results/dev_tables.md
	$(PY) scripts/score_t2.py $(DEV) > results/t2_score.md
	$(PY) scripts/t2_diagnostics.py $(DEV) > results/t2_diagnostics.md
	$(PY) scripts/ablations_report.py > results/ablations.md
	$(PY) scripts/extensions_report.py > results/extensions.md
	$(PY) scripts/l1_report.py $(L1) > results/l1_tables.md
	$(PY) scripts/l1_prior_check.py --report-only > results/l1_prior.md
	$(PY) scripts/posterior_draws_check.py --report-only > results/posterior_draws.md
	$(PY) scripts/confirmatory_oc.py > results/confirmatory_oc.md
	$(PY) scripts/confirmatory_report.py $(RAW)/rehearsal --standin > results/confirmatory_rehearsal.md
	$(PY) scripts/figures.py $(DEV)
	$(MAKE) --no-print-directory confirmatory-tables
	$(PY) scripts/paper_tables.py
	$(PY) -m pytest tests/test_paper.py
	$(MAKE) --no-print-directory verify-artifacts

reproduce-dev: study tables figures extensions

reproduce-paper: paper

verify-artifacts: check

test:
	ruff check .
	mypy src
	$(PY) -m pytest

study: $(DEV)

$(RAW)/dev_F1.csv $(RAW)/dev_F3.csv: $(RAW)/dev_%.csv:
	$(PY) scripts/dev_study.py --family $* --workers $(WORKERS) --out $@

$(RAW)/dev_F2_e%.csv:
	$(PY) scripts/dev_study.py --family F2 --eps-index $* --workers $(WORKERS) --out $@

tables: $(TABLES)

results/dev_tables.md: $(DEV)
	$(PY) scripts/dev_report.py $(DEV) > $@

results/t2_score.md: $(DEV)
	$(PY) scripts/score_t2.py $(DEV) > $@

results/t2_diagnostics.md: $(DEV)
	$(PY) scripts/t2_diagnostics.py $(DEV) > $@

# the exploratory parts; a dataset that went over the time limit only on a slower machine is
# retimed here from the same seeds (scripts/retime.py)
$(ABL) $(EXT) $(L1): $(RAW)/%.csv:
	$(PY) scripts/run_parts.py $* --workers $(WORKERS)

extensions: $(EXT_TABLES) results/l1_tables.md results/l1_prior.md $(RAW)/ext_ensemble_calibrated_L1.retimed.csv \
	results/posterior_draws.md results/confirmatory_oc.md

# datasets of a part that went over the 60 s limit only on the machine that ran them, rerun here
# from the same seeds; on a machine where none went over, the file holds only its header
$(RAW)/ext_ensemble_calibrated_L1.retimed.csv: $(RAW)/ext_ensemble_calibrated_L1.csv
	$(PY) scripts/retime.py ext_ensemble_calibrated_L1 --workers $(WORKERS)

results/l1_tables.md: $(L1)
	$(PY) scripts/l1_report.py $(L1) > $@

# a diagnostic chosen after the L1 results were seen (docs/linear_family.md)
$(RAW)/diag_l1_prior.csv:
	$(PY) scripts/l1_prior_check.py --workers $(WORKERS) > /dev/null

results/l1_prior.md: $(L1) $(RAW)/diag_l1_prior.csv
	$(PY) scripts/l1_prior_check.py --report-only > $@

# design of the confirmatory study (docs/SCOPE_REFINEMENT.md), from development data and stand-ins
$(RAW)/diag_posterior_399.csv:
	$(PY) scripts/posterior_draws_check.py --workers $(WORKERS) > /dev/null

results/posterior_draws.md: $(DEV) $(RAW)/diag_posterior_399.csv
	$(PY) scripts/posterior_draws_check.py --report-only > $@

results/confirmatory_oc.md:
	$(PY) scripts/confirmatory_oc.py > $@

results/ablations.md: $(DEV) $(ABL)
	$(PY) scripts/ablations_report.py > $@

results/extensions.md: $(DEV) $(EXT) $(L1)
	$(PY) scripts/extensions_report.py > $@

figures: $(DEV)
	$(PY) scripts/figures.py $(DEV)

rehearse-confirmatory:
	$(PY) scripts/confirmatory_rehearsal.py $(RAW)/rehearsal $(WORKERS)
	$(PY) scripts/confirmatory_report.py $(RAW)/rehearsal --standin > results/confirmatory_rehearsal.md

verify-protocol:
	@$(PY) -c "import hashlib; from offcal import confirmatory as cf; \
	print('PREREGISTRATION.md', hashlib.sha256(open('PREREGISTRATION.md','rb').read()).hexdigest()); \
	print('configuration     ', cf.config_sha256())"
	$(PY) scripts/verify_provenance.py

verify-confirmatory:
	$(PY) scripts/verify_provenance.py $(RAW)

reproduce-confirmatory:
	$(PY) scripts/run_confirmatory.py $(RAW) $(WORKERS)
	$(MAKE) --no-print-directory confirmatory-tables
	@echo "compare with the original execution: make compare-reproduction ORIGINAL=<archived files>"

confirmatory-tables: verify-confirmatory
	$(PY) scripts/confirmatory_report.py $(RAW) > results/confirmatory.md
	$(PY) scripts/confirmatory_figure.py $(RAW)
	$(PY) scripts/confirmatory_paper.py $(RAW)
	$(PY) scripts/posthoc_analyses.py $(RAW) > results/posthoc.md
	$(PY) scripts/numerical_verification.py $(RAW) > results/numerical_verification.md
	$(PY) -I scripts/independent_recomputation.py $(RAW) > results/independent_recomputation.md

# the record of the original execution (results/confirmatory_provenance.md) is written once,
# from the archived original files, and is not part of a reproduction: a new run has different
# timings and so different byte digests. A new run is compared with it by compare-reproduction.
provenance-record: verify-confirmatory
	$(PY) scripts/provenance_record.py $(RAW) > results/confirmatory_provenance.md

# verify a fresh run in NEW (default results/raw) against the original execution, whose archived
# files must be given as ORIGINAL (a separate directory); they are authenticated against the record
NEW ?= $(RAW)
compare-reproduction:
	@test -n "$(ORIGINAL)" || { echo "set ORIGINAL to the directory of the archived original files"; exit 2; }
	$(PY) scripts/compare_reproduction.py $(NEW) $(ORIGINAL)

# the numbers, tables and figures of the paper from the raw results, compared with the PDF
paper: figures
	$(PY) scripts/paper_tables.py
	$(PY) -m pytest tests/test_paper.py

# rewrite the manifest from the current files (only after a run that is meant to be the record)
manifest:
	$(PY) scripts/manifest.py $(DEV) $(TABLES) $(FIGS) $(ABL) $(EXT) $(EXT_TABLES) $(L1) results/l1_tables.md \
		$(RAW)/diag_l1_prior.csv results/l1_prior.md \
		$(RAW)/diag_posterior_399.csv results/posterior_draws.md results/confirmatory_oc.md \
		$(RAW)/ext_ensemble_calibrated_L1.retimed.csv $(REH) \
		$(CONF) results/confirmatory.md docs/figures/confirmatory.svg \
		results/posthoc.md docs/figures/confirmatory_calibration.svg \
		results/numerical_verification.md results/independent_recomputation.md \
		results/confirmatory_provenance.md $(wildcard results/paper_numbers/*)

check:
	$(PY) scripts/manifest.py --check

clean-raw:
	rm -f $(DEV)
