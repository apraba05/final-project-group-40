PYTHON := .venv/bin/python

.PHONY: setup questions pilot label-pilot label latency summary test submission splits features router router-final analysis demo trace eval clean

# Router and evaluation (CPU only). Override LABELS to point at another labels directory.
LABELS := labels

splits:
	$(PYTHON) -m router.splits --labels $(LABELS)

features:
	$(PYTHON) -m router.features

# Validation results only; the test sets are not scored.
router:
	$(PYTHON) -m router.run --labels $(LABELS)

# Scores the test sets. Run once, after both of us agree the setup is frozen.
router-final:
	$(PYTHON) -m router.run --labels $(LABELS) --final

# Validation numbers quoted in the report that router-final does not write out.
analysis:
	$(PYTHON) -m router.analysis --labels $(LABELS)

# Live demo of the main pre-router on validation (about 7 s). Route your own question with
# make demo Q="..." and, for multiple choice, CHOICES="option A|option B|...".
# Library log noise is hidden; run python -m router.demo directly to see it.
demo:
	@HF_HUB_OFFLINE=1 $(PYTHON) -m router.demo --labels $(LABELS) $(if $(Q),--question "$(Q)") $(if $(CHOICES),--choices "$(CHOICES)") 2>/dev/null

# Follow one random validation question through the pipeline: both models' real answers,
# the grader and the router's decision. SEED=n repeats a question.
trace:
	@HF_HUB_OFFLINE=1 $(PYTHON) -m router.trace --labels $(LABELS) $(if $(SEED),--seed $(SEED)) 2>/dev/null

# The whole evaluation from the committed labels: no GPU and no LLM calls.
# Setup is skipped when .venv already exists, so this also works offline (e.g. in Docker).
# Note that router-final scores the test sets.
eval:
	@test -x $(PYTHON) || $(MAKE) setup
	$(MAKE) splits features router router-final
	cat results/summary.md

# Remove caches and generated results. Never touches data/, labels/ or the GPU benchmark.
clean:
	rm -rf .pytest_cache
	find labelling router tests -name __pycache__ -prune -exec rm -rf {} +
	rm -f results/router_*.csv results/calibration.csv results/errors_by_group.csv
	rm -f results/failure_examples.md results/summary.md results/run_info.json
	rm -f figures/*.png figures/*.pdf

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

SUBMISSION := final-project-group-40.zip
# Paths that must never be in the submission. One letter of each tool name is
# bracketed so that this Makefile does not itself contain the names it bans.
FORBIDDEN := c[l]aude|\.m[c]p|\.venv|__pycache__|(^|/)logs/|\.DS_Store

# Build the submission zip from the last commit, list it, and fail on a banned path.
submission:
	git archive --format=zip --prefix=final-project-group-40/ -o $(SUBMISSION) HEAD
	unzip -Z1 $(SUBMISSION)
	@if unzip -Z1 $(SUBMISSION) | grep -iE '$(FORBIDDEN)'; then \
		echo "submission: banned path(s) listed above"; rm $(SUBMISSION); exit 1; \
	fi
	@echo "submission: $(SUBMISSION) is clean"
