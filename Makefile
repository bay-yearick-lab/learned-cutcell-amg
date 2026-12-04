PYTHON ?= .venv/bin/python

.PHONY: test verify benchmark ablation figures all

test:
	PYTHONPATH=src $(PYTHON) -m pytest

verify:
	PYTHONPATH=src $(PYTHON) scripts/verify.py

benchmark:
	PYTHONPATH=src $(PYTHON) scripts/train_and_benchmark.py

ablation:
	PYTHONPATH=src $(PYTHON) scripts/setup_and_ablation.py

figures:
	PYTHONPATH=src $(PYTHON) scripts/make_figures.py

all: test benchmark figures
