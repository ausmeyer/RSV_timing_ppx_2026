PYTHON = .venv/bin/python

.PHONY: all setup reproduce

all: setup
	$(MAKE) reproduce

setup:
	python3 -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Python 3.10-3.12 is required"'
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt
	Rscript scripts/install_r_packages.R

reproduce:
	$(PYTHON) -m src.download_data
	Rscript scripts/prepare_state_geometry.R
	$(PYTHON) -m src.run_pipeline
	$(PYTHON) -m src.summary
	Rscript src/figures.R
