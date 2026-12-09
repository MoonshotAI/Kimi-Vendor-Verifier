"""Offline tests: a model may stop instead of calling a tool only when every
tool the target calls is undeclared.

No endpoint is contacted; the scorer runs on a hand-built TaskState.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kimi_toolcall import kimi_toolcall_scorer
from utils import record_to_sample

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def _call(index: int, name: str, args: dict) -> dict:
    return {
        "id": f"functions.{name}:{index}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _score_model_that_stops(target_calls: list[dict]):
    record = {
        "id": "s1",
        "tools": [READ_TOOL],
        "messages": [
            {"role": "user", "content": "Show me README.md"},
            {"role": "assistant", "content": "", "tool_calls": target_calls},
        ],
    }
    sample = record_to_sample(record)
    state = TaskState(
        model=ModelName("kimi/m"),
        sample_id=sample.id,
        epoch=1,
        input=sample.input,
        messages=list(sample.input),
        metadata=sample.metadata,
    )
    state.output = ModelOutput.from_content(
        "kimi/m", "I can't help with that.", stop_reason="stop"
    )
    return asyncio.run(kimi_toolcall_scorer()(state, Target(sample.target)))


@pytest.mark.parametrize(
    ("target_calls", "expected"),
    [
        pytest.param(
            [_call(0, "read", {"path": "README.md"})], INCORRECT, id="declared"
        ),
        pytest.param([_call(0, "web_search", {"q": "x"})], CORRECT, id="undeclared"),
        pytest.param(
            [
                _call(0, "read", {"path": "README.md"}),
                _call(1, "web_search", {"q": "x"}),
            ],
            INCORRECT,
            id="declared-and-undeclared",
        ),
    ],
)
def test_stopping_is_excused_only_when_every_target_tool_is_undeclared(
    target_calls, expected
):
    assert _score_model_that_stops(target_calls).value == expected
