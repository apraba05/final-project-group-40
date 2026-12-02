PYTHON := .venv/bin/python

.PHONY: setup questions pilot label-pilot label latency summary test

# Create the virtual environment and install the pinned dependencies.
setup:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

# Rebuild data/questions.parquet and print the per-dataset counts.
questions:
	$(PYTHON) -m labelling.build_questions

# Try the prompts and parsers on a small local model (needs `ollama serve` running).
pilot:
	$(PYTHON) -m labelling.pilot_local

# The targets below need a GPU and vLLM (pip install -r requirements-gpu.txt).

# Quick end-to-end check: 20 questions per dataset with each model.
label-pilot:
	$(PYTHON) -m labelling.label --model small --limit 20 --out-dir labels/pilot
	$(PYTHON) -m labelling.label --model large --limit 20 --out-dir labels/pilot
	$(PYTHON) -m labelling.summarise labels/pilot

# Full run, small then large, in the background so it survives closing the terminal.
# Safe to rerun after an interruption: finished questions are skipped.
label:
	mkdir -p logs
	nohup sh -c "$(PYTHON) -m labelling.label --model small && $(PYTHON) -m labelling.label --model large" > logs/label_nohup.log 2>&1 &
	@echo "labelling started; follow it with: tail -f logs/label_nohup.log"

latency:
	$(PYTHON) -m labelling.latency_bench --model small
	$(PYTHON) -m labelling.latency_bench --model large

summary:
	$(PYTHON) -m labelling.summarise labels

test:
	$(PYTHON) -m pytest
