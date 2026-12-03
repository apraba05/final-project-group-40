"""Assign each question to train, val, test or the cross-domain test set."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from router.data import ROOT, load_frame

SEED = 42
XDOMAIN = "commonsense_qa"
FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}


def stratified_cut(frame: pd.DataFrame, fractions: dict[str, float], seed: int) -> pd.Series:
    """Shuffle within each (dataset, small correctness) stratum and cut by fraction."""
    # Repeated question texts are assigned once, so copies never straddle two splits.
    unique = frame.drop_duplicates("question")
    rng = np.random.default_rng(seed)
    names = list(fractions)
    by_question: dict[str, str] = {}
    for _, stratum in unique.groupby(["dataset", "small_correct"]):
        questions = rng.permutation(stratum["question"].to_numpy())
        edges = np.rint(np.cumsum(list(fractions.values())) * len(questions)).astype(int)
        for name, chunk in zip(names, np.split(questions, edges[:-1])):
            by_question.update(dict.fromkeys(chunk, name))
    return frame["question"].map(by_question)


def assign_splits(frame: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Split GSM8K and MMLU 60/20/20; all CommonsenseQA is the cross-domain test."""
    splits = pd.Series("xdomain_test", index=frame.index, name="split")
    pooled = frame[frame["dataset"] != XDOMAIN]
    splits.loc[pooled.index] = stratified_cut(pooled, FRACTIONS, seed)
    return splits


def reseed_splits(frame: pd.DataFrame, seed: int) -> pd.Series:
    """Reshuffle only train and val of the main split, for repeated runs."""
    # Test stays locked: reshuffling it would train some seeds on main test questions.
    splits = assign_splits(frame)
    pool = frame[splits.isin(["train", "val"])]
    splits.loc[pool.index] = stratified_cut(pool, {"train": 0.75, "val": 0.25}, seed)
    return splits


def main() -> None:
    """Write data/splits.csv for the main seed and print the counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "labels")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "splits.csv")
    args = parser.parse_args()

    frame = load_frame(args.labels)
    splits = assign_splits(frame)
    splits.rename_axis("qid").reset_index().to_csv(args.out, index=False, lineterminator="\n")
    table = frame.groupby(["dataset", splits])["small_correct"].agg(["size", "mean"])
    print(table.round(3).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
