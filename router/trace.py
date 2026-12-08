"""Follow one validation question through the whole pipeline.

Shows the question and answer key, the end of each model's real answer (from
labels/), what the grader read and whether it was right, then what the main
pre-router decided and what that decision cost. Picks a random validation
question each run; pass --seed to repeat one. The test sets are never read.
"""

import argparse
import json
import random
from pathlib import Path

from router.data import ROOT
from router.demo import OUTCOMES, load_router, outcome

LETTERS = "ABCDEFGHIJ"


def load_answers(labels: Path, model: str) -> dict[str, str]:
    """Each question's raw answer text from one model, keyed by qid."""
    with open(labels / f"{model}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return {row["qid"]: row["raw_output"] for row in rows}


def answer_end(text: str, lines: int = 2) -> list[str]:
    """The last few non-empty lines of an answer, where the final answer sits."""
    kept = [line.strip() for line in text.splitlines() if line.strip()]
    return kept[-lines:]


def show_model(name: str, text: str, parsed: str, correct: int) -> None:
    """Print the end of one model's answer and how the grader marked it."""
    print(f"\n{name} model's answer (last lines):")
    for line in answer_end(text):
        print(f"  | {line[:100]}")
    print(f"  grader read: {parsed}  ->  {'right' if correct else 'wrong'}")


def main() -> None:
    """Fit the router, pick a validation question and trace it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "labels")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    model, val, p, q, threshold = load_router(args.labels)
    i = random.Random(args.seed).randrange(len(val))
    row = val.iloc[i]
    qid = val.index[i]

    print(f"Question {qid} ({row['dataset']})")
    print(f"  {row['question'].strip()[:300]}")
    if row["choices"] is not None:
        for letter, choice in zip(LETTERS, row["choices"]):
            print(f"  {letter}. {choice}")
    print(f"  answer key: {row['gold']}")

    for name in ("small", "large"):
        text = load_answers(args.labels, name)[qid]
        show_model(name.capitalize(), text, row[f"{name}_parsed"], row[f"{name}_correct"])

    to_small = p[i] >= threshold
    choice = "small" if to_small else "large"
    cost = q.small_cost[i] if to_small else q.large_cost[i]
    print(f"\nRouter: p(small correct) = {p[i]:.2f}, threshold {threshold:.2f} -> {choice} model")
    print(f"  cost {cost:.2f}, against {q.large_cost[i]:.2f} for always using the large model")
    kind = outcome(to_small, row["small_correct"], row["large_correct"])
    if kind:
        print(f"  outcome: {kind} ({OUTCOMES[kind]})")
    else:
        print("  outcome: both models were wrong, so routing could not help")


if __name__ == "__main__":
    main()
