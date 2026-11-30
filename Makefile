PYTHON ?= python3     # needs Python 3.10+, e.g. make install PYTHON=python3.12
PY ?= .venv/bin/python

.PHONY: install data train test all seeds clean

install:  ## create .venv and install pinned dependencies
	$(PYTHON) -m venv .venv && .venv/bin/pip install --upgrade pip && .venv/bin/pip install -r requirements.txt

data:     ## download + verify the dataset, write the cleaned stream and EDA figures
	$(PY) data.py

train:    ## train the reference run (seed 42) on CPU
	$(PY) train.py --seed 42 --device cpu

test:     ## evaluate the reference run
	$(PY) test.py --seed 42

all: data train test

seeds:    ## five-seed study; extra seeds go to runs/, summary to reports/multi_seed/
	PYTHONPATH=src $(PY) -m water_quality_dt.multiseed --seeds 42 43 44 45 46

clean:    ## remove all generated outputs (keeps data/raw)
	rm -rf data/processed models logs reports runs
