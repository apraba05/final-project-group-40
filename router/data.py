"""Load the question set, labels, prices and latency benchmark (all read-only)."""

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
LABEL_FIELDS = ["parsed", "correct", "parse_ok", "prompt_tokens", "completion_tokens",
                "avg_logprob", "min_logprob"]


def load_labels(path: Path, model: str) -> pd.DataFrame:
    """Load one model's labels, indexed by qid, with columns prefixed by the model."""
    labels = pd.read_json(path, lines=True, dtype={"parsed": str})
    return labels.set_index("qid")[LABEL_FIELDS].add_prefix(f"{model}_")


def load_frame(labels_dir: Path) -> pd.DataFrame:
    """Join questions with both models' labels, keeping questions both have labelled."""
    questions = pd.read_parquet(ROOT / "data" / "questions.parquet").set_index("qid")
    small = load_labels(Path(labels_dir) / "small.jsonl", "small")
    large = load_labels(Path(labels_dir) / "large.jsonl", "large")
    return questions.join(small, how="inner").join(large, how="inner").sort_index()


def load_prices() -> dict:
    """Load the per-1M-token prices."""
    return yaml.safe_load((ROOT / "config" / "prices.yaml").read_text(encoding="utf-8"))


def load_latency() -> pd.DataFrame | None:
    """Load the latency benchmark indexed by (model, dataset), or None if not pushed."""
    path = ROOT / "results" / "latency_benchmark.csv"
    return pd.read_csv(path).set_index(["model", "dataset"]) if path.exists() else None
