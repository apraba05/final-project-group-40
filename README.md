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
```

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

To be documented once the question set is built.
