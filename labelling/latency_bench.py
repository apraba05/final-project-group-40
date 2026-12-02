"""Measure per-query latency by sending questions to a model one at a time."""

import argparse
import time
from pathlib import Path

import pandas as pd

from labelling.label import ROOT, generate, load_llm, load_questions

QUESTIONS_PER_DATASET = 50
WARMUP_QUERIES = 5
OUT_PATH = ROOT / "results" / "latency_benchmark.csv"


def time_queries(llm, questions: list[dict]) -> pd.DataFrame:
    """Answer each question on its own and record its latency and output length."""
    records = []
    for question in questions:
        start = time.perf_counter()
        result = generate(llm, [question])[0]
        records.append({"dataset": question["dataset"], "latency_s": time.perf_counter() - start,
                        "completion_tokens": len(result["logprobs"])})
    return pd.DataFrame(records)


def summarise_latency(timings: pd.DataFrame, model: str, gpu_name: str) -> pd.DataFrame:
    """Reduce per-query timings to one row per dataset."""
    by_dataset = timings.groupby("dataset", sort=False)
    summary = pd.DataFrame({
        "median_s": by_dataset["latency_s"].median(),
        "p95_s": by_dataset["latency_s"].quantile(0.95),
        "mean_completion_tokens": by_dataset["completion_tokens"].mean(),
    }).reset_index()
    summary.insert(0, "model", model)
    summary["gpu_name"] = gpu_name
    return summary


def save_summary(summary: pd.DataFrame, path: Path) -> None:
    """Write the summary, replacing any earlier rows for the same model."""
    if path.exists():
        earlier = pd.read_csv(path)
        summary = pd.concat([earlier[earlier["model"] != summary["model"].iloc[0]], summary])
    summary.to_csv(path, index=False)


def main() -> None:
    """Benchmark one model and add its rows to results/latency_benchmark.csv."""
    import torch  # installed with vLLM; imported here so the module loads without a GPU

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["small", "large"], required=True)
    args = parser.parse_args()

    questions = load_questions(QUESTIONS_PER_DATASET)
    llm = load_llm(args.model)
    # The first few queries are slow while the engine warms up, so they are not timed.
    time_queries(llm, questions[:WARMUP_QUERIES])
    summary = summarise_latency(time_queries(llm, questions), args.model, torch.cuda.get_device_name(0))
    save_summary(summary, OUT_PATH)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
