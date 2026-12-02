"""Checks on the committed question set and the helpers that build it."""

from pathlib import Path

import pandas as pd
import pytest

from labelling.build_questions import allocate_per_subject, make_row, parse_gsm8k_gold

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.parquet"
COLUMNS = ["qid", "dataset", "subject", "question", "choices", "gold"]
EXPECTED_COUNTS = {"gsm8k": 1500, "mmlu": 1500, "commonsense_qa": 1221}


@pytest.fixture(scope="module")
def questions() -> pd.DataFrame:
    """Load the committed question set once for all tests."""
    return pd.read_parquet(QUESTIONS_PATH)


def subset(questions: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Return the rows belonging to one dataset."""
    return questions[questions["dataset"] == dataset]


def test_columns(questions: pd.DataFrame) -> None:
    """The table has exactly the agreed columns, in order."""
    assert list(questions.columns) == COLUMNS


def test_qids_unique(questions: pd.DataFrame) -> None:
    """Every question has its own qid."""
    assert questions["qid"].is_unique


def test_qid_format(questions: pd.DataFrame) -> None:
    """Every qid is '{dataset}-{split}-{5-digit index}'."""
    pattern = r"(gsm8k-train|mmlu-test|commonsense_qa-validation)-\d{5}"
    assert questions["qid"].str.fullmatch(pattern).all()


def test_counts(questions: pd.DataFrame) -> None:
    """Each dataset contributes the expected number of questions."""
    assert questions["dataset"].value_counts().to_dict() == EXPECTED_COUNTS


def test_no_null_gold(questions: pd.DataFrame) -> None:
    """Every row has a gold answer."""
    assert questions["gold"].notna().all()


def test_mmlu_gold_is_a_to_d(questions: pd.DataFrame) -> None:
    """MMLU gold answers are one of the four option letters."""
    assert set(subset(questions, "mmlu")["gold"]) <= set("ABCD")


def test_commonsense_qa_gold_is_a_to_e(questions: pd.DataFrame) -> None:
    """CommonsenseQA gold answers are one of the five option letters."""
    assert set(subset(questions, "commonsense_qa")["gold"]) <= set("ABCDE")


def test_gsm8k_gold_is_numeric(questions: pd.DataFrame) -> None:
    """Every GSM8K gold answer parses as a number."""
    for gold in subset(questions, "gsm8k")["gold"]:
        float(gold)


def test_choice_counts(questions: pd.DataFrame) -> None:
    """GSM8K has no choices, MMLU has four and CommonsenseQA has five."""
    assert subset(questions, "gsm8k")["choices"].isna().all()
    assert (subset(questions, "mmlu")["choices"].map(len) == 4).all()
    assert (subset(questions, "commonsense_qa")["choices"].map(len) == 5).all()


def test_subject_only_set_for_mmlu(questions: pd.DataFrame) -> None:
    """Subject is filled for every MMLU row and null everywhere else."""
    is_mmlu = questions["dataset"] == "mmlu"
    assert questions.loc[is_mmlu, "subject"].notna().all()
    assert questions.loc[~is_mmlu, "subject"].isna().all()


def test_parse_gsm8k_gold() -> None:
    """The parser keeps only the final number and drops thousands separators."""
    assert parse_gsm8k_gold("3 + 4 = <<3+4=7>>7\n#### 7") == "7"
    assert parse_gsm8k_gold("lots of steps\n####  1,234,567 ") == "1234567"


def test_make_row_qid() -> None:
    """Indices are zero-padded to five digits."""
    assert make_row("gsm8k", "train", 123, "q", "1")["qid"] == "gsm8k-train-00123"


def test_allocate_per_subject() -> None:
    """Seats follow subject size, sum to the total and never drop below one."""
    assert allocate_per_subject({"a": 600, "b": 300, "c": 100}, 10) == {"a": 6, "b": 3, "c": 1}
    assert allocate_per_subject({"big": 995, "tiny": 5}, 10) == {"big": 9, "tiny": 1}
