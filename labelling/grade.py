"""Parse a model's final answer out of its raw output and grade it against gold."""

import re

LETTERS = "ABCDE"
# The lookbehind stops the minus in '10-5' from being read as a negative sign.
NUMBER = r"(?<![\d.])-?\d+(?:\.\d+)?"


def after_last_answer(text: str) -> str | None:
    """Return the text after the last 'Answer:', or None if there is no marker."""
    parts = re.split(r"answer\s*:", text, flags=re.IGNORECASE)
    return parts[-1] if len(parts) > 1 else None


def normalize_number(number: str) -> str:
    """Write a number canonically, so '18.0' and '18' compare equal."""
    value = float(number)
    return str(int(value)) if value == int(value) else str(value)


def parse_number(text: str) -> str | None:
    """Return the number after the last 'Answer:', else the last number in the text."""
    text = text.replace("$", "").replace("−", "-")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 1,234 -> 1234
    tail = after_last_answer(text)
    if tail is not None:
        match = re.search(NUMBER, tail)
        if match:
            return normalize_number(match.group())
    numbers = re.findall(NUMBER, text)
    return normalize_number(numbers[-1]) if numbers else None


def parse_letter(text: str, n_choices: int) -> str | None:
    """Return the letter after the last 'Answer:', else the last standalone valid letter."""
    # Standalone means not part of a word, so the B in '(B)' or '**B**' counts
    # but the B in 'Bank' does not.
    standalone_letter = rf"(?<![A-Za-z])[{LETTERS[:n_choices]}](?![A-Za-z])"
    tail = after_last_answer(text)
    if tail is not None:
        match = re.search(standalone_letter, tail)
        if match:
            return match.group()
    letters = re.findall(standalone_letter, text)
    return letters[-1] if letters else None


def grade(row: dict, output: str) -> dict:
    """Grade one raw model output: returns parsed, parse_ok and correct (0/1)."""
    if row["choices"] is None:
        parsed = parse_number(output)
        gold = normalize_number(row["gold"])
    else:
        parsed = parse_letter(output, len(row["choices"]))
        gold = row["gold"]
    return {"parsed": parsed, "parse_ok": parsed is not None, "correct": int(parsed == gold)}
