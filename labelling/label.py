"""Label the question set with one model's answers using vLLM (run on the GPU machine)."""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from labelling.grade import grade
from labelling.prompts import build_messages, max_tokens

ROOT = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((ROOT / "config" / "labelling.yaml").read_text())


def load_questions(limit: int | None) -> list[dict]:
    """Load the question set, optionally sampling `limit` questions per dataset."""
    questions = pd.read_parquet(ROOT / "data" / "questions.parquet")
    if limit is not None:
        questions = questions.groupby("dataset", sort=False).sample(limit, random_state=CONFIG["seed"])
    return questions.to_dict("records")


def done_qids(path: Path) -> set[str]:
    """Return the qids already written to a labels file (empty if it does not exist)."""
    if not path.exists():
        return set()
    return {json.loads(line)["qid"] for line in path.read_text().splitlines() if line}


def pending_questions(questions: list[dict], done: set[str]) -> list[dict]:
    """Return the questions that still need a label."""
    return [question for question in questions if question["qid"] not in done]


def split_into_chunks(items: list, size: int) -> list[list]:
    """Split a list into consecutive chunks of at most `size` items."""
    return [items[start:start + size] for start in range(0, len(items), size)]


def summarise_logprobs(logprobs: list[float]) -> dict:
    """Return the mean and minimum token log-probability (None if there are no tokens)."""
    if not logprobs:
        return {"avg_logprob": None, "min_logprob": None}
    return {"avg_logprob": sum(logprobs) / len(logprobs), "min_logprob": min(logprobs)}


def build_row(question: dict, model: str, raw_output: str, prompt_tokens: int,
              logprobs: list[float], latency_s: float) -> dict:
    """Build one labels row from a question and the model's plain output data."""
    return {
        "qid": question["qid"],
        "model": model,
        "raw_output": raw_output,
        **grade(question, raw_output),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": len(logprobs),
        "latency_s": latency_s,
        **summarise_logprobs(logprobs),
    }


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to a JSON-lines file, one row per line."""
    with path.open("a") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def load_llm(model: str):
    """Load a model into vLLM; `model` is 'small' or 'large'."""
    from vllm import LLM  # imported here so the rest of the module works without a GPU

    return LLM(
        model=CONFIG["models"][model],
        max_model_len=CONFIG["max_model_len"],
        gpu_memory_utilization=CONFIG["gpu_memory_utilization"],
        seed=CONFIG["seed"],
    )


def generate(llm, questions: list[dict]) -> list[dict]:
    """Answer a batch of questions; returns text, prompt_tokens and logprobs for each."""
    from vllm import SamplingParams

    params = [
        SamplingParams(temperature=0, max_tokens=max_tokens(q["dataset"]), logprobs=1, seed=CONFIG["seed"])
        for q in questions
    ]
    outputs = llm.chat([build_messages(q) for q in questions], params, use_tqdm=False)
    results = []
    for output in outputs:
        completion = output.outputs[0]
        # Each position maps token id -> Logprob; keep the one for the token actually generated.
        logprobs = [position[token].logprob for token, position in zip(completion.token_ids, completion.logprobs)]
        results.append({"raw_output": completion.text, "prompt_tokens": len(output.prompt_token_ids),
                        "logprobs": logprobs})
    return results


def label_chunk(llm, model: str, questions: list[dict]) -> list[dict]:
    """Answer and grade one chunk of questions."""
    start = time.perf_counter()
    results = generate(llm, questions)
    # Batched generation has no per-question time, so share the chunk time equally.
    latency_s = (time.perf_counter() - start) / len(questions)
    return [build_row(question, model, latency_s=latency_s, **result)
            for question, result in zip(questions, results)]


def setup_logging(model: str) -> None:
    """Log to the console and to logs/label_{model}_{timestamp}.log."""
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"label_{model}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(log_path), logging.StreamHandler()])


def main() -> None:
    """Label every pending question with the chosen model, saving after each chunk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["small", "large"], required=True)
    parser.add_argument("--limit", type=int, help="questions per dataset (default: all)")
    parser.add_argument("--out-dir", type=Path, default=Path("labels"))
    args = parser.parse_args()

    setup_logging(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.model}.jsonl"
    questions = load_questions(args.limit)
    pending = pending_questions(questions, done_qids(out_path))
    logging.info("%d questions, %d already labelled, %d to do", len(questions),
                 len(questions) - len(pending), len(pending))
    if not pending:
        return

    llm = load_llm(args.model)
    done = 0
    for chunk in split_into_chunks(pending, CONFIG["chunk_size"]):
        rows = label_chunk(llm, args.model, chunk)
        append_rows(out_path, rows)
        done += len(rows)
        accuracy = sum(row["correct"] for row in rows) / len(rows)
        logging.info("%d/%d done, chunk accuracy %.3f", done, len(pending), accuracy)


if __name__ == "__main__":
    main()
