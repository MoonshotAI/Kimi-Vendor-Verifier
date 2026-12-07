"""Offline tests: the tool-call scorer must check the raw arguments string.

inspect-ai parses ``function.arguments`` before the scorer sees it. Invalid
JSON becomes ``{}`` and arguments that do not start with ``{`` are YAML-loaded
into the first parameter, so the scorer has to use the raw string the vendor
returned. No endpoint is contacted; KimiAPI runs against an httpx mock
transport.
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

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]


def _completion(arguments: str) -> dict:
    return {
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
                            "function": {"name": "exec", "arguments": arguments},
                        }
                    ],
                },
            }
        ],
    }


def _sse(arguments: str) -> str:
    chunks = [
        {
            "id": "cmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "exec", "arguments": arguments},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "cmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return body + "data: [DONE]\n\n"


def _score(arguments: str, stream: bool, metadata: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if stream:
            return httpx.Response(
                200,
                text=_sse(arguments),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_completion(arguments))

    async def run():
        api = KimiAPI(
            "m",
            base_url="http://mock.invalid/v1",
            api_key="test",
            stream=stream,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        api.initialize()
        result = await api.generate(
            [ChatMessageUser(content="run ls")],
            convert_tools(TOOLS),
            "auto",
            GenerateConfig(),
        )
        output = result[0] if isinstance(result, tuple) else result
        state = TaskState(
            model=ModelName("kimi/m"),
            sample_id=1,
            epoch=1,
            input=[],
            messages=[],
            output=output,
            metadata={"tools": TOOLS, **(metadata or {})},
        )
        return await kimi_toolcall_scorer()(state, Target(""))

    return asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True], ids=["nostream", "stream"])
def test_valid_arguments_pass(stream):
    score = _score('{"command":"ls"}', stream)
    assert score.value == CORRECT, score.explanation


@pytest.mark.parametrize("stream", [False, True], ids=["nostream", "stream"])
@pytest.mark.parametrize(
    "arguments, expected_check",
    [
        # Not JSON at all: inspect-ai YAML-loads it into {"command": "ls -la"}.
        ("ls -la", "invalid_json"),
        # JSON, but not an object: also YAML-loaded into the first parameter.
        ('"ls"', "non_object_arguments"),
        # Two concatenated objects: inspect-ai parses this to {}.
        ('{"command":"ls"}{"command":"pwd"}', "multi_dict_concat"),
        # Leaked special token after the object: inspect-ai parses this to {}.
        ('{"command":"ls"}<|tool_call_end|>', "control_token_leak"),
        ('{"command":"ls"', "invalid_json"),
    ],
)
def test_malformed_raw_arguments_are_classified(arguments, expected_check, stream):
    score = _score(arguments, stream)
    assert score.value == INCORRECT, score.explanation
    errors = json.loads(score.answer)
    assert expected_check in errors[0]["checks"], errors
    # The reported arguments must be what the vendor sent, not a re-serialized
    # dict produced by inspect-ai's parser.
    assert errors[0]["arguments"] == arguments[:200]


@pytest.mark.parametrize("stream", [False, True], ids=["nostream", "stream"])
def test_forbidden_arguments_match_raw_string(stream):
    forbidden = '{"command":": null}"}'
    score = _score(forbidden, stream, {"forbidden_arguments": [forbidden]})
    assert score.value == INCORRECT, score.explanation
    assert "forbidden arguments" in score.explanation
