PYTHON := .venv/bin/python

.PHONY: setup questions test

# Create the virtual environment and install the pinned dependencies.
setup:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

# Rebuild data/questions.parquet and print the per-dataset counts.
questions:
	$(PYTHON) -m labelling.build_questions

test:
	$(PYTHON) -m pytest
