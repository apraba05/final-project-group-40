"""Live demo of the main pre-router (text + embeddings, decision tree).

Fits the router as run.py does, picks its threshold on validation, then shows
one validation question for each routing outcome, the outcome counts over all
validation questions, and how the router compares with random routing at the
same cost. Pass --question (and optionally --choices) to route a new question.
Validation only; the test sets are never read.
"""

import argparse
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from router.cost import PRE, normalised_costs
from router.data import ROOT, load_frame, load_prices
from router.features import build_embeddings, build_matrix, build_text_features, embedding_text, \
    load_encoder, text_row
from router.models import fit_tuned, predict
from router.routing import Questions, curve, operating_point, pick_threshold, success
from router.splits import assign_splits

FEATURE_SET, MODEL = "text+embeddings", "tree"
OUTCOMES = {
    "saved": "sent to small, small was right",
    "rescued": "sent to large, only large was right",
    "wasted": "sent to large, small was already right",
    "missed": "sent to small, only large was right",
}


def outcome(to_small: bool, small_ok: int, large_ok: int) -> str | None:
    """Name what routing this question achieved, or None when the choice made no difference."""
    if to_small:
        if small_ok:
            return "saved"
        return "missed" if large_ok else None
    if not small_ok:
        return "rescued" if large_ok else None
    return "wasted"


def fit_router(frame: pd.DataFrame, splits: pd.Series) -> tuple[object, np.ndarray]:
    """Fit the main pre-router on train, tuned on val; return it and its val probabilities."""
    x = build_matrix(frame, build_embeddings(frame), FEATURE_SET, build_text_features(frame))
    y = frame["small_correct"].to_numpy()
    train, val = (splits == "train").to_numpy(), (splits == "val").to_numpy()
    model, _ = fit_tuned(MODEL, x[train], y[train], x[val], y[val])
    return model, predict(model, x[val])


def new_question_features(question: str, choices: list[str] | None) -> np.ndarray:
    """Features for a question typed at the command line, in the same column order as training."""
    row = {"dataset": "mmlu" if choices else "gsm8k", "subject": None,
           "question": question, "choices": choices}
    text = pd.DataFrame([text_row(row)])
    vector = load_encoder().encode([embedding_text(row)], show_progress_bar=False)
    return np.hstack([text.to_numpy(dtype=float), vector]).astype(float)


def load_router(labels: Path) -> tuple[object, pd.DataFrame, np.ndarray, Questions, float]:
    """Fit the main pre-router and pick its threshold on validation, as run.py does."""
    frame = load_frame(labels)
    splits = assign_splits(frame)
    model, p = fit_router(frame, splits)
    val = frame[splits == "val"]
    small, large, _ = normalised_costs(val, "real", load_prices())
    q = Questions(val["small_correct"].to_numpy(), val["large_correct"].to_numpy(), small, large)
    threshold = pick_threshold(curve(q, p, PRE), q.large_ok.mean())
    return model, val, p, q, threshold


def show_examples(val: pd.DataFrame, p: np.ndarray, threshold: float) -> None:
    """Print one validation question for each outcome."""
    to_small = p >= threshold
    kinds = [outcome(s, a, b) for s, a, b in zip(to_small, val["small_correct"], val["large_correct"])]
    for kind, meaning in OUTCOMES.items():
        i = kinds.index(kind)
        row = val.iloc[i]
        question = textwrap.shorten(row["question"], 90, placeholder="...")
        print(f"\n[{kind}] {meaning}")
        print(f"  {row['dataset']}: {question}")
        print(f"  p(small correct) = {p[i]:.2f} -> {'small' if to_small[i] else 'large'} model")
    counts = pd.Series(kinds).value_counts()
    print("\nOutcomes over all validation questions")
    for kind, meaning in OUTCOMES.items():
        print(f"  {kind:8} {counts.get(kind, 0):4}   {meaning}")


def main() -> None:
    """Fit the router and print the demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "labels")
    parser.add_argument("--question", default="")
    parser.add_argument("--choices", default="", help="options separated by |")
    args = parser.parse_args()

    model, val, p, q, threshold = load_router(args.labels)

    if args.question:
        choices = [c.strip() for c in args.choices.split("|")] if args.choices else None
        p_new = float(predict(model, new_question_features(args.question, choices))[0])
        print(f"Question: {args.question}")
        print(f"p(small correct) = {p_new:.2f}, threshold {threshold:.2f} -> "
              f"{'small' if p_new >= threshold else 'large'} model")
        return

    print(f"Main pre-router ({FEATURE_SET}, {MODEL}); threshold picked on validation: {threshold:.2f}")
    show_examples(val, p, threshold)
    point = operating_point(q, p, threshold, PRE)
    check = success(q, point)
    print(f"\nRouter:  accuracy {point['accuracy']:.1%} at cost {point['cost']:.3f}, "
          f"{point['share_small']:.0%} of questions to the small model")
    print(f"Random at the same cost: {check['random_accuracy']:.1%} "
          f"(95% interval {check['random_low']:.1%} to {check['random_high']:.1%})")
    print(f"Passes the success test: {'yes' if check['passes'] else 'no'}")


if __name__ == "__main__":
    main()
