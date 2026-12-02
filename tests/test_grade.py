"""Edge cases for answer parsing and grading."""

import pytest

from labelling.grade import grade, parse_letter, parse_number
from labelling.prompts import build_messages, max_tokens

GSM8K_ROW = {"dataset": "gsm8k", "question": "What is 9 + 9?", "choices": None, "gold": "18"}
MMLU_ROW = {"dataset": "mmlu", "question": "Pick one.",
            "choices": ["red", "green", "blue", "pink"], "gold": "B"}


@pytest.mark.parametrize("text, expected", [
    ("9 + 9 = 18\nAnswer: 18", "18"),
    ("Answer: 18.0", "18"),
    ("Answer: $1,234", "1234"),
    ("Answer: -7", "-7"),
    ("Answer: 3.75", "3.75"),
    ("Answer: 18.", "18"),
    ("**Answer:** 18 dollars", "18"),
    ("answer: 42", "42"),
    ("Answer: 5\nWait, I made a mistake.\nAnswer: 6", "6"),
    ("She has 10-5 = 5 apples, then buys 2, so 7 in total.", "7"),
    ("The total is $2,500,000.00", "2500000"),
    ("Answer: unknown, though 12 seems likely", "12"),
    ("The total is 12.\nAnswer: unknown", None),
    ("I am not sure.", None),
    ("", None),
])
def test_parse_number(text: str, expected: str | None) -> None:
    """Numbers are read from after 'Answer:' first, then from the end of the text."""
    assert parse_number(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Green is right.\nAnswer: B", "B"),
    ("Answer: (B)", "B"),
    ("Answer: B.", "B"),
    ("Answer: **B**", "B"),
    ("**Answer:** B. green", "B"),
    ("Answer: The correct option is C", "C"),
    ("Answer: A\nActually no.\nAnswer: D", "D"),
    ("It cannot be A, so the best choice is (C).", "C"),
    ("Answer: E", None),
    ("A is tempting but wrong.\nAnswer: green", None),
    ("Answer: Blue", None),
    ("no idea, sorry", None),
    ("", None),
])
def test_parse_letter(text: str, expected: str | None) -> None:
    """Letters are read from after 'Answer:' first, then from the end of the text."""
    assert parse_letter(text, n_choices=4) == expected


def test_parse_letter_respects_number_of_choices() -> None:
    """E is valid for a five-option question but not for a four-option one."""
    assert parse_letter("Answer: E", n_choices=5) == "E"


def test_grade_correct_number() -> None:
    """A right numeric answer in a different format still counts."""
    assert grade(GSM8K_ROW, "Answer: 18.00") == {"parsed": "18", "parse_ok": True, "correct": 1}


def test_grade_wrong_letter() -> None:
    """A parsed but wrong letter is a parse success and a wrong answer."""
    assert grade(MMLU_ROW, "Answer: C") == {"parsed": "C", "parse_ok": True, "correct": 0}


def test_grade_garbage() -> None:
    """Unparseable output is a parse failure and a wrong answer."""
    assert grade(MMLU_ROW, "???") == {"parsed": None, "parse_ok": False, "correct": 0}
    assert grade(GSM8K_ROW, "???") == {"parsed": None, "parse_ok": False, "correct": 0}


def test_build_messages_multiple_choice() -> None:
    """Multiple-choice prompts list lettered options and ask for a letter."""
    system, user = build_messages(MMLU_ROW)
    assert (system["role"], user["role"]) == ("system", "user")
    assert "A. red\nB. green\nC. blue\nD. pink" in user["content"]
    assert user["content"].endswith("'Answer: <letter>'.")


def test_build_messages_gsm8k() -> None:
    """GSM8K prompts have no options and ask for a number."""
    user = build_messages(GSM8K_ROW)[1]
    assert user["content"].startswith("What is 9 + 9?")
    assert user["content"].endswith("'Answer: <number>'.")


def test_max_tokens() -> None:
    """Token budgets come from config/prompts.yaml."""
    assert [max_tokens(d) for d in ("gsm8k", "mmlu", "commonsense_qa")] == [512, 384, 384]
