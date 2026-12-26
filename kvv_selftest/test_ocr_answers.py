"""Offline checks for OCRBench answer aliases."""

import asyncio
from types import SimpleNamespace

import pytest
from inspect_ai.scorer import CORRECT, INCORRECT, Target

from ocr_bench import match_answer, ocrbench_scorer


@pytest.mark.parametrize("category", ["Scene Text Recognition", "Handwritten Mathematical Expression Recognition"])
def test_empty_alias_cannot_make_an_unrelated_prediction_correct(category):
    assert not match_answer("blue", ["red", " \n "], category)
    assert not match_answer("", [""], category)
    assert match_answer("blue", ["", "blue"], category)


def test_single_reference_is_not_a_list_of_characters():
    assert not match_answer("red", "green", "Scene Text Recognition")
    assert match_answer("GREEN", "green", "Scene Text Recognition")


@pytest.mark.parametrize("metadata", [{"answers": ["", "red"]}, {}])
def test_scorer_handles_empty_aliases_in_metadata_and_target(metadata):
    score = ocrbench_scorer()
    target = Target("['', 'red']")
    for text, expected in [("blue", INCORRECT), ("RED", CORRECT)]:
        state = SimpleNamespace(output=SimpleNamespace(completion=text), metadata=metadata)
        assert asyncio.run(score(state, target)).value == expected
