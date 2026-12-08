# final-project-group-40

Course project for CS3346 (Introduction to Artificial Intelligence, Western University).
We build a learned router that predicts, from the question alone, whether a small LLM
will answer it correctly. Questions the small model is likely to get right are sent to
it, and the rest go to a large model, with the aim of keeping most of the large model's
accuracy at a fraction of its cost.

## Setup

Requires Python 3.11 and `make`.

```bash
make setup      # create .venv and install requirements.txt
make test       # run the test suite
make questions  # rebuild data/questions.parquet
make pilot      # try prompts and grading on a local Ollama model (run `ollama serve` first)
```

## Reproduce

Every number in `results/` and every plot in `figures/` can be rebuilt from the
committed labels (`labels/small.jsonl`, `labels/large.jsonl`) on a CPU. No GPU and
no LLM calls are needed.

```bash
make eval   # setup (if .venv is missing), splits, features, router, router-final; prints results/summary.md
make clean  # remove caches and generated results (never data/ or labels/)
```

`make eval` includes `router-final`, which scores the test and cross-domain sets.
To rerun only the validation results, use `make splits features router`.
`make analysis` prints the validation numbers the report quotes but `results/`
does not hold: within-dataset AUROC, the value of sending a whole dataset to the
large model, and GSM8K accuracy by fifth of small-model confidence.

`make demo` shows the main pre-router at work on validation: one question for
each routing outcome, the outcome counts, and the router against random routing
at the same cost. `make demo Q="your question"` routes a new question, and
`CHOICES="A|B|C|D"` makes it multiple choice. It takes about 7 s and never reads
the test sets.

`make trace` follows one random validation question through the whole pipeline:
the question and answer key, the end of each model's real answer from `labels/`,
what the grader read, and what the main pre-router decided and what that cost.
`make trace SEED=1` repeats a question.

With Docker, the image installs `requirements.txt` (CPU-only torch) and downloads
the embedding model at build time, so the run itself works offline:

```bash
docker build -t router-eval .
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/figures:/app/figures" router-eval
```

The two mounts copy the outputs back to your checkout; without them they stay in
the container.

To regenerate the labels themselves you need an NVIDIA GPU; see
[Labelling (GPU)](#labelling-gpu). That is optional: the committed labels are the
ones the results were computed from.

Run time and hardware. The validation pipeline (`make splits features router`)
took 1 min 41 s natively and 4 min 36 s in Docker, both on an Apple M2 Pro
(arm64, 16 GB). `make router-final`, which also scores the two test sets, took
2 min 0 s natively on the same machine.
The Docker image is about 2.8 GB.

Router overhead is a timing, so it is measured once and saved in
`results/overhead_saved.csv`. Later runs, in Docker too, read that file, so the
overhead, latency and GPU-time cost rows repeat. `make clean` keeps it; delete it
to time the routers again on your own machine.

## Labelling (GPU)

The labelling scripts run both models over the question set with
[vLLM](https://docs.vllm.ai), which needs Linux and an NVIDIA GPU. On Windows,
use WSL2:

1. Install an up-to-date NVIDIA driver on Windows, then install WSL2 with Ubuntu
   (`wsl --install` in an administrator PowerShell).
2. Inside Ubuntu, check the GPU is visible with `nvidia-smi`.
3. Install Python 3.11 and `make`, then clone this repo inside the Linux
   filesystem (not under `/mnt/c`, which is slow).
4. Create the environment and add the GPU dependencies:

```bash
make setup
.venv/bin/python -m pip install -r requirements-gpu.txt
```

Then run:

```bash
make label-pilot  # 20 questions per dataset with each model, into labels/pilot/
make label        # full run in the background: small model, then large
make latency      # one-at-a-time latency benchmark -> results/latency_benchmark.csv
make summary      # accuracy and small/large overlap -> labels/summary.csv
```

`make label` writes `labels/small.jsonl` and `labels/large.jsonl` and logs to
`logs/`. It saves after every chunk and skips questions that are already
labelled, so it can be rerun after an interruption. Models and run settings
are in `config/labelling.yaml`.

## Layout

| Path         | Contents                                              |
| ------------ | ----------------------------------------------------- |
| `config/`    | Prompt templates and model prices                     |
| `data/`      | The question set (`questions.parquet`, committed)     |
| `labelling/` | Scripts that build the question set and label answers |
| `labels/`    | Both models' graded answers to every question        |
| `router/`    | The router model                                      |
| `tests/`     | Tests                                                 |
| `results/`   | Experiment outputs                                    |
| `figures/`   | Plots for the report                                  |

## Data

`data/questions.parquet` holds the 4,221 questions every model is labelled on. It is
built by `labelling/build_questions.py` (`make questions`) with seed 42, and each
dataset is pinned to a fixed Hugging Face revision, so a rebuild reproduces the
committed file exactly.

| Dataset       | Hugging Face id      | Config | Split        | Questions | Selection                                  | License |
| ------------- | -------------------- | ------ | ------------ | --------- | ------------------------------------------ | ------- |
| GSM8K         | `openai/gsm8k`       | `main` | `train`      | 1,500     | Random sample of 7,473                     | MIT     |
| MMLU          | `cais/mmlu`          | `all`  | `test`       | 1,500     | Random sample of 14,042, stratified        | MIT     |
| CommonsenseQA | `tau/commonsense_qa` | -      | `validation` | 1,221     | The whole split                            | MIT     |

Licenses are as listed on each dataset's Hugging Face card.

The MMLU sample is proportional to subject size across all 57 subjects, with at least
one question per subject (in practice 11 to 164).

Columns:

| Column     | Description                                                                         |
| ---------- | ----------------------------------------------------------------------------------- |
| `qid`      | `{dataset}-{split}-{original_index:05d}`, e.g. `gsm8k-train-00123`. Stable, unique.  |
| `dataset`  | `gsm8k`, `mmlu` or `commonsense_qa`                                                 |
| `subject`  | MMLU subject; null for the other datasets                                           |
| `question` | Question text                                                                       |
| `choices`  | Answer options in label order (4 for MMLU, 5 for CommonsenseQA); null for GSM8K     |
| `gold`     | GSM8K: the number after `####`, commas removed. MMLU: A-D. CommonsenseQA: A-E.      |

`original_index` is the row's position in the source split, so a qid always points
back to the same source question.
