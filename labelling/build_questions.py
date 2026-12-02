"""Build data/questions.parquet: the fixed question set every model is labelled on."""

import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset

SEED = 42
SAMPLE_SIZE = 1500
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.parquet"
LETTERS = "ABCDE"

# Pinned Hugging Face revisions, so a rebuild always fetches the same rows.
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
COMMONSENSE_QA_REVISION = "94630fe30dad47192a8546eb75f094926d47e155"


def make_row(dataset: str, split: str, index: int, question: str, gold: str,
             subject: str | None = None, choices: list[str] | None = None) -> dict:
    """Return one question row; the qid looks like 'gsm8k-train-00123'."""
    return {
        "qid": f"{dataset}-{split}-{index:05d}",
        "dataset": dataset,
        "subject": subject,
        "question": question,
        "choices": choices,
        "gold": gold,
    }


def parse_gsm8k_gold(answer: str) -> str:
    """Extract the final number from a GSM8K solution (the text after '####')."""
    return answer.split("####")[-1].strip().replace(",", "")


def allocate_per_subject(subject_sizes: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` across subjects in proportion to size, at least 1 each."""
    n_rows = sum(subject_sizes.values())
    allocation = {s: max(1, n * total // n_rows) for s, n in subject_sizes.items()}
    leftover = total - sum(allocation.values())
    # Rounding down leaves a few seats over: give them to the largest remainders.
    by_remainder = sorted(subject_sizes, key=lambda s: (-(subject_sizes[s] * total % n_rows), s))
    for subject in by_remainder[:leftover]:
        allocation[subject] += 1
    return allocation


def build_gsm8k() -> list[dict]:
    """Sample GSM8K train questions with their numeric gold answers."""
    rows = load_dataset("openai/gsm8k", "main", split="train", revision=GSM8K_REVISION)
    indices = sorted(random.Random(SEED).sample(range(len(rows)), SAMPLE_SIZE))
    return [
        make_row("gsm8k", "train", i, rows[i]["question"], parse_gsm8k_gold(rows[i]["answer"]))
        for i in indices
    ]


def build_mmlu() -> list[dict]:
    """Sample MMLU test questions, stratified by subject, with letter gold answers."""
    rows = load_dataset("cais/mmlu", "all", split="test", revision=MMLU_REVISION)
    indices_by_subject: dict[str, list[int]] = {}
    for index, subject in enumerate(rows["subject"]):
        indices_by_subject.setdefault(subject, []).append(index)
    sizes = {subject: len(indices) for subject, indices in indices_by_subject.items()}
    allocation = allocate_per_subject(sizes, SAMPLE_SIZE)

    rng = random.Random(SEED)
    picked: list[int] = []
    # Sorted so the sample does not depend on the row order of the source file.
    for subject in sorted(indices_by_subject):
        picked += rng.sample(indices_by_subject[subject], allocation[subject])
    return [
        make_row("mmlu", "test", i, rows[i]["question"], LETTERS[rows[i]["answer"]],
                 subject=rows[i]["subject"], choices=list(rows[i]["choices"]))
        for i in sorted(picked)
    ]


def build_commonsense_qa() -> list[dict]:
    """Take every CommonsenseQA validation question (the test split has no gold)."""
    rows = load_dataset("tau/commonsense_qa", split="validation", revision=COMMONSENSE_QA_REVISION)
    # The source lists each question's choice texts in label order (A to E) already.
    return [
        make_row("commonsense_qa", "validation", i, row["question"], row["answerKey"],
                 choices=list(row["choices"]["text"]))
        for i, row in enumerate(rows)
    ]


def main() -> None:
    """Build the question set, write it to disk and print the counts."""
    questions = pd.DataFrame(build_gsm8k() + build_mmlu() + build_commonsense_qa())
    questions.to_parquet(OUTPUT_PATH, index=False)
    print(f"wrote {OUTPUT_PATH}")
    print(questions["dataset"].value_counts(sort=False).to_string(header=False))
    print(f"mmlu subjects: {questions['subject'].nunique()}")


if __name__ == "__main__":
    main()
