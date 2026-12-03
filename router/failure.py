"""Where the router goes wrong: error rates by group, calibration and worst examples."""

import numpy as np
import pandas as pd

from router.features import CATEGORY_OF

EXAMPLES = 10


def error_flags(frame: pd.DataFrame, to_small: np.ndarray) -> pd.DataFrame:
    """Flag the two kinds of wrong routing for each question."""
    return pd.DataFrame({
        # Sent to the small model, which failed where the large one would have succeeded.
        "lost_answer": to_small & (frame["small_correct"] == 0) & (frame["large_correct"] == 1),
        # Sent to the large model although the small one already had it right.
        "wasted_call": ~to_small & (frame["small_correct"] == 1),
    }, index=frame.index)


def errors_by_group(frame: pd.DataFrame, to_small: np.ndarray) -> pd.DataFrame:
    """Rates of both errors by dataset, MMLU category and question length."""
    flags = error_flags(frame, to_small)
    flags["share_small"] = to_small
    lengths = frame["question"].str.len()
    groups = {
        "dataset": frame["dataset"],
        "mmlu_category": frame["subject"].map(CATEGORY_OF),
        # Rank first so ties cannot produce duplicate bin edges.
        "length": pd.qcut(lengths.rank(method="first"), min(3, len(frame)),
                          labels=["short", "medium", "long"][:min(3, len(frame))]),
    }
    tables = []
    for name, key in groups.items():
        grouped = flags.groupby(key, observed=True)
        table = grouped.mean()
        table.insert(0, "n", grouped.size())
        tables.append(table.rename_axis("group").reset_index().assign(grouping=name))
    return pd.concat(tables, ignore_index=True)


def reliability(p: np.ndarray, truth: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted probability against observed accuracy in equal-width bins."""
    which = np.minimum((p * bins).astype(int), bins - 1)
    table = pd.DataFrame({"bin": which, "predicted": p, "observed": truth}).groupby("bin")
    return table.mean().assign(n=table.size()).reset_index()


def example_block(row: pd.Series, p: float) -> str:
    """One failure example in Markdown."""
    text = " ".join(row["question"].split())
    return (f"- `{row.name}` p={p:.3f} (gold {row['gold']}, small {row['small_parsed']}, "
            f"large {row['large_parsed']}): {text[:300]}")


def worst_examples(frame: pd.DataFrame, p: np.ndarray, to_small: np.ndarray) -> str:
    """The most confidently wrong routings in each direction."""
    flags = error_flags(frame, to_small)
    scored = frame.assign(p=p)
    sections = [
        ("Routed small and lost the answer (most confident first)", "lost_answer", False),
        ("Routed large although small was right (most confident first)", "wasted_call", True),
    ]
    lines = []
    for title, flag, ascending in sections:
        worst = scored[flags[flag]].sort_values("p", ascending=ascending).head(EXAMPLES)
        lines += [f"### {title}", ""]
        lines += [example_block(row, row["p"]) for _, row in worst.iterrows()] or ["- none"]
        lines.append("")
    return "\n".join(lines)
