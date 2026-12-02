"""Turn a question row into chat messages, using the templates in config/prompts.yaml."""

from pathlib import Path

import yaml

PROMPTS_PATH = Path(__file__).resolve().parent.parent / "config" / "prompts.yaml"
PROMPTS = yaml.safe_load(PROMPTS_PATH.read_text())
LETTERS = "ABCDE"


def format_choices(choices: list[str]) -> str:
    """Format options one per line as 'A. ...', 'B. ...'."""
    return "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, choices))


def build_messages(row: dict) -> list[dict]:
    """Return the system and user chat messages for one question row."""
    parts = [row["question"]]
    if row["choices"] is not None:
        parts.append(format_choices(row["choices"]))
    parts.append(PROMPTS[row["dataset"]]["instruction"])
    return [
        {"role": "system", "content": PROMPTS["system"]},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def max_tokens(dataset: str) -> int:
    """Return the output token budget for a dataset."""
    return PROMPTS[dataset]["max_tokens"]
