# One-command reproduction (roadmap step 16). `make reproduce` runs the tests, regenerates every
# raw result of the development study from its seeds, rebuilds the tables and figures, and checks
# every file against results/MANIFEST.sha256. The development study takes about 2.5 hours on
# 4 cores; WORKERS sets the number of processes.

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

.PHONY: reproduce test study tables figures paper manifest check clean-raw

reproduce: test study tables figures check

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

figures: $(DEV)
	$(PY) scripts/figures.py $(DEV)

# the paper: number macros and tables from the raw results, then LaTeX
paper: figures
	$(PY) scripts/paper_tables.py
	cd paper && latexmk -pdf -interaction=nonstopmode -quiet main.tex

# rewrite the manifest from the current files (only after a run that is meant to be the record)
manifest:
	$(PY) scripts/manifest.py $(DEV) $(TABLES) $(FIGS)

check:
	$(PY) scripts/manifest.py --check

clean-raw:
	rm -f $(DEV)
