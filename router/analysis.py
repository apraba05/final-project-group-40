"""Validation numbers quoted in the report that run.py does not write out.

Prints the within-dataset AUROC of every router, what moving a whole dataset to
the large model gains, and small- and large-model accuracy by fifth of the small
model's confidence on GSM8K. Validation only; the test sets are never read.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from router.cost import normalised_costs
from router.data import ROOT, load_frame, load_prices
from router.features import FEATURE_SETS, build_embeddings, build_matrix, build_text_features
from router.models import auroc
from router.run import fit_variants
from router.splits import assign_splits

DATASETS = ["gsm8k", "mmlu"]


def within_dataset_auroc(val: pd.DataFrame, variants: dict) -> pd.DataFrame:
    """AUROC of each router on all validation questions and on each dataset alone."""
    truth = val["small_correct"].to_numpy()
    rows = []
    for (feature_set, model), variant in variants.items():
        p = variant["p"]["val"]
        row = {"feature_set": feature_set, "model": model, "pooled": auroc(truth, p)}
        for dataset in DATASETS:
            mask = (val["dataset"] == dataset).to_numpy()
            row[dataset] = auroc(truth[mask], p[mask])
        rows.append(row)
    return pd.DataFrame(rows)


def escalation_value(val: pd.DataFrame, prices: dict) -> pd.DataFrame:
    """Answers gained and lost, and extra cost, from sending one whole dataset to the large model."""
    small_cost, large_cost, _ = normalised_costs(val, "real", prices)
    rows = []
    for dataset in DATASETS:
        mask = (val["dataset"] == dataset).to_numpy()
        part = val[mask]
        gained = int(((part["large_correct"] == 1) & (part["small_correct"] == 0)).sum())
        lost = int(((part["large_correct"] == 0) & (part["small_correct"] == 1)).sum())
        # Spread over all validation questions, like every other cost in the report.
        extra = float((large_cost[mask] - small_cost[mask]).sum() / len(val))
        points = 100 * (gained - lost) / len(val)
        rows.append({"dataset": dataset, "gained": gained, "lost": lost, "extra_cost": extra,
                     "points_per_0.1_cost": points / extra * 0.1})
    return pd.DataFrame(rows)


def confidence_fifths(val: pd.DataFrame) -> pd.DataFrame:
    """Small- and large-model accuracy on GSM8K by fifth of average token log-probability."""
    gsm8k = val[val["dataset"] == "gsm8k"]
    fifth = pd.qcut(gsm8k["small_avg_logprob"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    table = gsm8k.groupby(fifth, observed=True)[["small_correct", "large_correct"]].mean()
    return table.assign(n=gsm8k.groupby(fifth, observed=True).size()).rename_axis("fifth (1 = least confident)")


def main() -> None:
    """Fit the routers as run.py does and print the three tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "labels")
    args = parser.parse_args()

    frame = load_frame(args.labels)
    splits = assign_splits(frame)
    embeddings, text = build_embeddings(frame), build_text_features(frame)
    matrices = {name: build_matrix(frame, embeddings, name, text) for name in FEATURE_SETS}
    variants = fit_variants(frame, splits, matrices, ["val"])
    val = frame[splits == "val"]

    print("Within-dataset AUROC (validation)")
    print(within_dataset_auroc(val, variants).round(3).to_string(index=False))
    print("\nSending a whole dataset to the large model (validation, real prices)")
    print(escalation_value(val, load_prices()).round(3).to_string(index=False))
    print("\nGSM8K accuracy by fifth of small-model confidence (validation)")
    print(confidence_fifths(val).round(3).to_string())


if __name__ == "__main__":
    main()
