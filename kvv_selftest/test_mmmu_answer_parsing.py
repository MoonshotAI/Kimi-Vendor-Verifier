"""Offline tests for the MMMU-Pro answer-line parser.

The prompt asks for a final line ``Answer: $LETTER``. When the model follows
the letter with the option text, capitals inside that text must not count as
extra choices and push the parser into the whole-response fallback.
"""

from __future__ import annotations

import random
import string
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmmu_pro_vision import parse_multi_choice_response

CHOICES = list(string.ascii_uppercase[:10])
INDEX2ANS = {letter: f"option {letter.lower()}" for letter in CHOICES}
# Reasoning that mentions other options, as model answers usually do.
REASONING = "Option (A) ignores friction and (C) double counts the work. "


@pytest.mark.parametrize(
    "answer_line, expected",
    [
        ("Answer: B", "B"),
        ("Answer: **B**", "B"),
        ("Answer: (B)", "B"),
        ("Answer: $B$", "B"),
        ("Answer: \\boxed{B}", "B"),
        ("Answer: B. Increase in GDP", "B"),
        ("Answer: B) Decreasing returns to scale", "B"),
        ("Answer: B - Higher Entropy", "B"),
        ("Answer: **J** (Joule heating)", "J"),
        ("Answer: Option E", "E"),
    ],
)
def test_answer_line_letter_is_used(answer_line, expected):
    random.seed(0)
    response = REASONING + "\n" + answer_line
    assert parse_multi_choice_response(response, CHOICES, INDEX2ANS) == expected


def test_ambiguous_answer_line_still_falls_back():
    # Two standalone letters: keep the existing whole-response heuristics.
    response = "The answer is (D).\nAnswer: I think D"
    assert parse_multi_choice_response(response, CHOICES, INDEX2ANS) == "D"


@pytest.mark.parametrize(
    "answer_line, expected",
    [
        # Capitals next to digits or punctuation in the option text are not
        # other choices; only the token right after "Answer:" counts.
        ("Answer: B. 3D rendering", "B"),
        ("Answer: B) F-test", "B"),
        ("Answer: B. C++", "B"),
        ("Answer: B. A-frame", "B"),
        ("Answer: **B** - 3D rendering", "B"),
        ("Answer: $\\boxed{B}$ (F-test)", "B"),
        ("Answer: Option B: C++\nIt compiles.", "B"),
    ],
)
def test_option_text_after_answer_letter_is_not_scanned(answer_line, expected):
    random.seed(0)
    response = REASONING + "\n" + answer_line
    assert parse_multi_choice_response(response, CHOICES, INDEX2ANS) == expected


@pytest.mark.parametrize(
    "answer_line, expected",
    [
        # Fullwidth punctuation, parentheses and letters behave like ASCII.
        ("Answer: B． 3D rendering", "B"),  # B．
        ("Answer: （B） 3D rendering", "B"),  # （B）
        ("Answer: B） 3D rendering", "B"),  # B）
        ("Answer: B： 3D rendering", "B"),  # B：
        ("Answer: B、 3D rendering", "B"),  # B、
        ("Answer: Ｂ. 3D rendering", "B"),  # Ｂ.
        ("Answer: Ｂ． 3D rendering", "B"),  # Ｂ．
    ],
)
def test_fullwidth_answer_line_letter_is_used(answer_line, expected):
    random.seed(0)
    response = "Reject (A) and (C).\n" + answer_line
    assert parse_multi_choice_response(response, CHOICES, INDEX2ANS) == expected
