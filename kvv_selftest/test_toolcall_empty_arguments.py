"""Offline tests: ``{}`` is only an empty-arguments defect if the tool needs arguments.

A tool declared with no parameters (or only optional ones) is called
correctly with ``{}``. The scorer must not count that as
``empty_or_meaningless``. No endpoint is contacted; KimiAPI runs against an
httpx mock transport.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from inspect_ai.model import ChatMessageUser, GenerateConfig, ModelName
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kimi_model import KimiAPI
from kimi_toolcall import kimi_toolcall_scorer
from utils import convert_tools


def _tool(name: str, parameters: dict) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


TOOLS = [
    _tool("agents_list", {"type": "object", "properties": {}}),
    _tool(
        "session_status",
        {
            "type": "object",
            "properties": {"session_key": {"type": "string"}},
        },
    ),
    _tool(
        "exec",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    ),
]


def _score(name: str, arguments: str, tools: list[dict] = TOOLS):
    completion = {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                },
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion)

    async def run():
        api = KimiAPI(
            "m",
            base_url="http://mock.invalid/v1",
            api_key="test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        api.initialize()
        output, _ = await api.generate(
            [ChatMessageUser(content="go")],
            convert_tools(tools),
            "auto",
            GenerateConfig(),
        )
        state = TaskState(
            model=ModelName("kimi/m"),
            sample_id=1,
            epoch=1,
            input=[],
            messages=[],
            output=output,
            metadata={"tools": tools},
        )
        return await kimi_toolcall_scorer()(state, Target(""))

    return asyncio.run(run())


@pytest.mark.parametrize("name", ["agents_list", "session_status"])
def test_empty_object_for_tool_without_required_arguments_passes(name):
    score = _score(name, "{}")
    assert score.value == CORRECT, (score.explanation, score.answer)


def test_empty_object_for_tool_with_required_arguments_fails():
    score = _score("exec", "{}")
    assert score.value == INCORRECT
    checks = json.loads(score.answer)[0]["checks"]
    assert checks.get("empty_or_meaningless") is True
    assert checks.get("schema_validation") is True


def test_empty_object_for_undeclared_tool_still_fails():
    score = _score("not_declared", "{}")
    assert score.value == INCORRECT
    checks = json.loads(score.answer)[0]["checks"]
    assert checks.get("unknown_tool") is True
    assert checks.get("empty_or_meaningless") is True


def test_placeholder_values_still_fail_for_optional_arguments():
    score = _score("session_status", '{"session_key": ":"}')
    assert score.value == INCORRECT
    checks = json.loads(score.answer)[0]["checks"]
    assert checks.get("empty_or_meaningless") is True


@pytest.mark.parametrize(
    "function",
    [
        {"name": "list_all"},
        {"name": "list_all", "parameters": None},
    ],
    ids=["no_parameters_key", "parameters_none"],
)
def test_empty_object_for_tool_declared_without_parameters_passes(function):
    # convert_tools treats a missing ``parameters`` as ``{}``; the scorer must
    # register such a tool too, instead of reporting it as unknown.
    tools = [{"type": "function", "function": function}]
    score = _score("list_all", "{}", tools=tools)
    assert score.value == CORRECT, (score.explanation, score.answer)
