"""Tests for the labelling helpers and the label summary, using fake model outputs."""

import json
from pathlib import Path

import pytest

from labelling.label import (
    append_rows,
    build_row,
    done_qids,
    pending_questions,
    split_into_chunks,
    summarise_logprobs,
)
from labelling.summarise import summarise

QUESTION = {"qid": "gsm8k-train-00001", "dataset": "gsm8k", "question": "What is 9 + 9?",
            "choices": None, "gold": "18"}


def fake_label(qid: str, model: str, correct: int) -> dict:
    """Return a labels row with only the fields the summary reads."""
    return {"qid": qid, "model": model, "correct": correct, "parse_ok": True, "completion_tokens": 10}


def test_resume_skips_done_qids(tmp_path: Path) -> None:
    """Questions already in the labels file are not labelled again."""
    path = tmp_path / "small.jsonl"
    append_rows(path, [{"qid": "a"}, {"qid": "b"}])
    questions = [{"qid": "a"}, {"qid": "b"}, {"qid": "c"}]
    assert done_qids(path) == {"a", "b"}
    assert pending_questions(questions, done_qids(path)) == [{"qid": "c"}]


def test_done_qids_without_file(tmp_path: Path) -> None:
    """A first run, with no labels file yet, has nothing done."""
    assert done_qids(tmp_path / "missing.jsonl") == set()


def test_append_rows_adds_to_existing_file(tmp_path: Path) -> None:
    """Appending twice keeps the earlier rows."""
    path = tmp_path / "small.jsonl"
    append_rows(path, [{"qid": "a"}])
    append_rows(path, [{"qid": "b"}])
    assert [json.loads(line)["qid"] for line in path.read_text().splitlines()] == ["a", "b"]


def test_split_into_chunks() -> None:
    """The last chunk holds whatever is left over."""
    assert split_into_chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]


def test_summarise_logprobs() -> None:
    """Mean and minimum of a known list."""
    summary = summarise_logprobs([-0.1, -0.3, -0.8])
    assert summary["avg_logprob"] == pytest.approx(-0.4)
    assert summary["min_logprob"] == -0.8


def test_summarise_logprobs_empty() -> None:
    """An empty output has no log-probabilities to summarise."""
    assert summarise_logprobs([]) == {"avg_logprob": None, "min_logprob": None}


def test_build_row_fields_and_types() -> None:
    """A row has every agreed field, in order, with the right types."""
    row = build_row(QUESTION, "small", "9 + 9 = 18\nAnswer: 18", prompt_tokens=40,
                    logprobs=[-0.2, -0.4], latency_s=0.5)
    expected_types = {
        "qid": str, "model": str, "raw_output": str, "parsed": str, "parse_ok": bool, "correct": int,
        "prompt_tokens": int, "completion_tokens": int, "latency_s": float,
        "avg_logprob": float, "min_logprob": float,
    }
    assert set(row) == set(expected_types)
    for field, expected_type in expected_types.items():
        assert type(row[field]) is expected_type, field
    assert (row["parsed"], row["correct"], row["completion_tokens"]) == ("18", 1, 2)
    json.dumps(row)  # must be serialisable as a JSON line


def test_summarise_overlap_and_oracle(tmp_path: Path) -> None:
    """Hand-made labels give the expected per-model and overlap numbers."""
    # Four questions: small-only, large-only, both and neither correct.
    small = [1, 0, 1, 0]
    large = [0, 1, 1, 0]
    qids = [f"mmlu-test-{i:05d}" for i in range(4)]
    append_rows(tmp_path / "small.jsonl", [fake_label(q, "small", c) for q, c in zip(qids, small)])
    append_rows(tmp_path / "large.jsonl", [fake_label(q, "large", c) for q, c in zip(qids, large)])

    summary = summarise(tmp_path).set_index("model")
    assert summary.loc["small", ["dataset", "n", "accuracy"]].tolist() == ["mmlu", 4, 0.5]
    assert summary.loc["large", "accuracy"] == 0.5
    assert summary.loc["small", "parse_fail_pct"] == 0
    assert summary.loc["small", "mean_completion_tokens"] == 10
    overlap = summary.loc["small+large"]
    assert overlap[["small_only_pct", "large_only_pct", "both_pct", "neither_pct"]].tolist() == [25, 25, 25, 25]
    assert overlap["oracle_accuracy"] == 0.75
    assert overlap["n"] == 4


def test_summarise_single_model(tmp_path: Path) -> None:
    """With only one model labelled there is no overlap row."""
    append_rows(tmp_path / "small.jsonl", [fake_label("gsm8k-train-00001", "small", 1)])
    assert summarise(tmp_path)["model"].tolist() == ["small"]
