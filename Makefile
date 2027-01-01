# One-command reproduction (roadmap step 16).
#   make reproduce-dev     every development result from its seeds: the main study on F1 to F3,
#                          the linear family, the ablations, methods 11 and 12, the L1 prior check,
#                          and their tables and figures (about 30 hours on 4 cores)
#   make reproduce-paper   the paper from those results
#   make verify-artifacts  every file against results/MANIFEST.sha256
#   make reproduce         all of the above, after the tests
#   make rehearse-confirmatory  the confirmatory pipeline on stand-ins (no held-out family)
#   make verify-protocol   the hashes that identify the frozen protocol
#   make reproduce-confirmatory  the confirmatory study (only after the preregistration-v1.0 tag;
#                          about 4 hours on 8 cores) and its report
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

.PHONY: reproduce reproduce-dev reproduce-paper verify-artifacts test study tables figures paper \
	manifest check clean-raw extensions rehearse-confirmatory verify-protocol reproduce-confirmatory

reproduce: test reproduce-dev reproduce-paper verify-artifacts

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
	print('configuration     ', cf.config_sha256()); \
	print('frozen and unchanged:', cf.heldout_allowed())"
	@git rev-parse --verify --quiet refs/tags/preregistration-v1.0^{commit} || echo "no preregistration-v1.0 tag"

reproduce-confirmatory:
	$(PY) scripts/run_confirmatory.py $(RAW) $(WORKERS)
	$(PY) scripts/confirmatory_report.py $(RAW) > results/confirmatory.md
	$(PY) scripts/confirmatory_figure.py $(RAW)

# the paper: number macros and tables from the raw results, then LaTeX
paper: figures
	$(PY) scripts/paper_tables.py
	cd paper && latexmk -pdf -interaction=nonstopmode -quiet main.tex

# rewrite the manifest from the current files (only after a run that is meant to be the record)
manifest:
	$(PY) scripts/manifest.py $(DEV) $(TABLES) $(FIGS) $(ABL) $(EXT) $(EXT_TABLES) $(L1) results/l1_tables.md \
		$(RAW)/diag_l1_prior.csv results/l1_prior.md \
		$(RAW)/diag_posterior_399.csv results/posterior_draws.md results/confirmatory_oc.md \
		$(RAW)/ext_ensemble_calibrated_L1.retimed.csv $(REH) \
		$(CONF) results/confirmatory.md docs/figures/confirmatory.svg

check:
	$(PY) scripts/manifest.py --check

clean-raw:
	rm -f $(DEV)
