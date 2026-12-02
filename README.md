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
| `router/`    | The router model                                      |
| `tests/`     | Tests                                                 |
| `results/`   | Experiment outputs                                    |
| `figures/`   | Plots for the report                                  |
| `report/`    | The written report                                    |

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
