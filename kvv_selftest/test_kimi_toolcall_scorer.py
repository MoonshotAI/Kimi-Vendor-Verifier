"""Offline tests: kimi_toolcall_scorer target unknown-tool handling."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from inspect_ai.model import ChatMessageAssistant, ModelOutput
from inspect_ai.model._model_output import ChatCompletionChoice
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kimi_toolcall

_DECLARED_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def _stopped_state(target_tool_calls: list[dict]) -> TaskState:
    return TaskState(
        model="kimi/test",
        sample_id="sample-1",
        epoch=1,
        input="call tools",
        messages=[],
        output=ModelOutput(
            model="kimi/test",
            choices=[
                ChatCompletionChoice(
                    message=ChatMessageAssistant(content="Done."),
                    stop_reason="stop",
                )
            ],
        ),
        metadata={
            "tools": _DECLARED_TOOLS,
            "target_assistant_msg": {
                "role": "assistant",
                "tool_calls": target_tool_calls,
            },
        },
    )


def _score(target_tool_calls: list[dict]):
    scorer = kimi_toolcall.kimi_toolcall_scorer()
    return asyncio.run(scorer(_stopped_state(target_tool_calls), Target("")))


def test_stop_is_incorrect_when_target_mixes_valid_and_undeclared_tool_calls():
    result = _score(
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "undeclared_tool", "arguments": '{"x": 1}'},
            },
        ]
    )
    assert result.value == INCORRECT


def test_stop_is_incorrect_when_target_has_declared_invalid_args_and_undeclared_tool():
    result = _score(
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{not-json"},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "undeclared_tool", "arguments": '{"x": 1}'},
            },
        ]
    )
    assert result.value == INCORRECT


def test_stop_is_incorrect_when_target_has_only_valid_declared_tool_call():
    result = _score(
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
            }
        ]
    )
    assert result.value == INCORRECT


def test_stop_is_correct_when_every_target_tool_call_is_undeclared():
    result = _score(
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "undeclared_a", "arguments": '{"x": 1}'},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "undeclared_b", "arguments": '{"y": 2}'},
            },
        ]
    )
    assert result.value == CORRECT
