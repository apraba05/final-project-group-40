"""Summarise a labels directory into summary.csv: per-model accuracy and small/large overlap."""

import sys
from pathlib import Path

import pandas as pd


def load_labels(labels_dir: Path) -> pd.DataFrame:
    """Load every .jsonl file in a labels directory into one table."""
    labels = pd.concat(pd.read_json(path, lines=True) for path in sorted(labels_dir.glob("*.jsonl")))
    # A qid looks like 'gsm8k-train-00123', so the dataset is everything before the split.
    labels["dataset"] = labels["qid"].str.rsplit("-", n=2).str[0]
    return labels


def summarise_models(labels: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (dataset, model) with its size, accuracy and output stats."""
    groups = labels.groupby(["dataset", "model"], sort=False)
    return pd.DataFrame({
        "n": groups.size(),
        "accuracy": groups["correct"].mean(),
        "parse_fail_pct": 100 * (1 - groups["parse_ok"].mean()),
        "mean_completion_tokens": groups["completion_tokens"].mean(),
    }).reset_index()


def summarise_overlap(labels: pd.DataFrame) -> pd.DataFrame:
    """Return one row per dataset saying which of the two models got each question right."""
    # Only questions labelled by both models can be compared.
    correct = labels.pivot(index=["dataset", "qid"], columns="model", values="correct").dropna()
    small, large = correct["small"] == 1, correct["large"] == 1
    outcomes = pd.DataFrame({
        "n": 1,
        "small_only_pct": 100 * (small & ~large),
        "large_only_pct": 100 * (~small & large),
        "both_pct": 100 * (small & large),
        "neither_pct": 100 * (~small & ~large),
        # An oracle router is right whenever at least one model is right.
        "oracle_accuracy": (small | large).astype(float),
    })
    groups = outcomes.groupby("dataset", sort=False)
    overlap = groups.mean()
    overlap["n"] = groups.size()
    overlap = overlap.reset_index()
    overlap.insert(1, "model", "small+large")
    return overlap


def summarise(labels_dir: Path) -> pd.DataFrame:
    """Build the full summary table for a labels directory."""
    labels = load_labels(labels_dir)
    tables = [summarise_models(labels)]
    if {"small", "large"} <= set(labels["model"]):
        tables.append(summarise_overlap(labels))
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """Write <labels dir>/summary.csv and print it."""
    labels_dir = Path(sys.argv[1])
    summary = summarise(labels_dir)
    summary.to_csv(labels_dir / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
