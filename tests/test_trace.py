from router.trace import answer_end


def test_answer_end_keeps_last_non_empty_lines():
    text = "Step 1: add.\n\n12 + 30 = 42\n\nAnswer: 42\n"
    assert answer_end(text) == ["12 + 30 = 42", "Answer: 42"]


def test_answer_end_handles_short_answers():
    assert answer_end("Answer: B") == ["Answer: B"]
