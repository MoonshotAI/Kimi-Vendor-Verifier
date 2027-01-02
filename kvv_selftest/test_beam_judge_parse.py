"""Offline tests: beam_judge score parsers handle non-dict JSON safely."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beam import beam_judge


class _StubJudge:
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **_):
        reply = self.replies.pop(0)
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.mark.parametrize("raw", ['"1.0"', "1.0", "[1.0]", "null", "true", "0"])
def test_non_dict_json_does_not_raise_attribute_error(raw):
    assert beam_judge._parse_judge_score(raw) == 0
    assert beam_judge._parse_float_score(raw) == 0.0


def test_list_wrapped_score_object_falls_back_to_regex():
    raw = '[{"score": 1.0, "reason": "ok"}]'
    assert beam_judge._parse_judge_score(raw) == 1
    assert beam_judge._parse_float_score(raw) == 1.0


def test_valid_and_edge_dict_scores():
    assert beam_judge._parse_judge_score('{"score": 1.0}') == 1
    assert beam_judge._parse_judge_score('{"score": 0.5}') == 0
    assert beam_judge._parse_float_score('{"score": 0.5}') == 0.5
    assert beam_judge._parse_judge_score('{"score": null}') == 0
    assert beam_judge._parse_float_score('{"score": null}') == 0.0
    assert beam_judge._parse_judge_score('{"score": "inf"}') == 0


def test_run_survives_non_dict_json_judge_replies(tmp_path, monkeypatch):
    answers_path = tmp_path / "answers.jsonl"
    output_path = tmp_path / "scores.jsonl"
    rows = [
        {
            "chat_id": 1,
            "question_type": "information_extraction",
            "question_index": 0,
            "question": "q0",
            "gold_answer": "a",
            "rubric": ["item 1", "item 2"],
            "response": "answer",
            "finish_reason": "stop",
            "completion_id": "cmpl-0",
            "error": None,
        },
        {
            "chat_id": 1,
            "question_type": "event_ordering",
            "question_index": 1,
            "question": "q1",
            "gold_answer": "a",
            "rubric": ["event 1", "event 2"],
            "response": "1 then 2",
            "finish_reason": "stop",
            "completion_id": "cmpl-1",
            "error": None,
        },
    ]
    answers_path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    judge = _StubJudge(["null", '{"score": 1.0}', '"1.0"'])
    monkeypatch.setattr(beam_judge, "AsyncOpenAI", lambda **_: judge)
    args = argparse.Namespace(
        answers=str(answers_path),
        output=str(output_path),
        judge_model="judge",
        judge_base_url="http://x",
        judge_api_key="k",
        judge_reasoning_effort="",
        judge_max_tokens=16,
        judge_temperature=0.3,
        concurrency=1,
        max_retries=1,
        timeout=1,
        limit=0,
        fail_on_errors=False,
    )

    asyncio.run(beam_judge.run(args))

    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    by_idx = {r["question_index"]: r for r in records}
    assert by_idx[0]["score"] == 0.5
    assert by_idx[0]["judge_errors"] == 0
    assert by_idx[1]["score"] == 0.0
    assert by_idx[1]["judge_errors"] == 0
