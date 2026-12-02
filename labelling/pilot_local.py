"""Pilot the prompts and parsers on a small local model served by Ollama."""

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from labelling.grade import grade
from labelling.prompts import build_messages, max_tokens

MODEL = "qwen2.5:1.5b"
SEED = 42
QUESTIONS_PER_DATASET = 20
OLLAMA_URL = "http://localhost:11434/api/chat"
ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "logs" / "pilot_local.jsonl"


def pull_model() -> None:
    """Make sure Ollama is installed and the pilot model is downloaded."""
    if shutil.which("ollama") is None:
        sys.exit("ollama is not installed. Run: brew install ollama")
    subprocess.run(["ollama", "pull", MODEL], check=True)


def chat(messages: list[dict], max_new_tokens: int) -> dict:
    """Send one chat request to Ollama and return the reply text and its token count."""
    body = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "seed": SEED, "num_predict": max_new_tokens},
    }
    request = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request) as response:
        reply = json.load(response)
    return {"output": reply["message"]["content"], "output_tokens": reply["eval_count"]}


def run_pilot() -> pd.DataFrame:
    """Answer and grade a small sample of questions from each dataset."""
    questions = pd.read_parquet(ROOT / "data" / "questions.parquet")
    sample = questions.groupby("dataset", sort=False).sample(QUESTIONS_PER_DATASET, random_state=SEED)
    records = []
    for row in sample.to_dict("records"):
        reply = chat(build_messages(row), max_tokens(row["dataset"]))
        records.append({"qid": row["qid"], "dataset": row["dataset"], "gold": row["gold"],
                        **reply, **grade(row, reply["output"])})
    return pd.DataFrame(records)


def print_report(results: pd.DataFrame) -> None:
    """Print the summary table and two raw outputs per dataset."""
    by_dataset = results.groupby("dataset", sort=False)
    table = pd.DataFrame({
        "n": by_dataset.size(),
        "accuracy": by_dataset["correct"].mean(),
        "parse_fail_rate": 1 - by_dataset["parse_ok"].mean(),
        "mean_output_tokens": by_dataset["output_tokens"].mean(),
    })
    print(table.round(3).to_string())
    for _, rows in by_dataset:
        for row in rows.head(2).to_dict("records"):
            print(f"\n--- {row['qid']} (gold {row['gold']}, parsed {row['parsed']}) ---")
            print(row["output"])


def main() -> None:
    """Run the pilot, save every raw output to logs/ and print the report."""
    pull_model()
    results = run_pilot()
    LOG_PATH.parent.mkdir(exist_ok=True)
    results.to_json(LOG_PATH, orient="records", lines=True)
    print(f"wrote {LOG_PATH}")
    print_report(results)


if __name__ == "__main__":
    main()
