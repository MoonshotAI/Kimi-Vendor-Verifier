"""Offline tests: kimi_toolcall must send each tool exactly as the dataset has it.

The scorer validates tool-call arguments against the dataset's raw
``parameters`` schema, so the request must carry that same schema. inspect-ai's
ToolParams model only keeps a subset of JSON Schema; this checks that keywords
it does not model (and the function-level ``strict`` flag) still reach the
vendor. No endpoint is contacted; KimiAPI runs against an httpx mock transport.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from inspect_ai.model import ChatMessageUser, GenerateConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kimi_model import KimiAPI
from utils import convert_tools

# Keywords taken from the shipped toolcall dataset (minimum, maximum, const,
# minLength/maxLength, minItems/maxItems, patternProperties, strict) plus
# $ref/$defs and oneOf.
EXEC_TOOL = {
    "type": "function",
    "function": {
        "name": "exec",
        "description": "Run a shell command.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1, "maxLength": 4096},
                "timeout": {"type": "integer", "minimum": 1, "maximum": 600},
                "mode": {"type": "string", "const": "foreground"},
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 8,
                },
                "env": {
                    "type": "object",
                    "patternProperties": {"^(.*)$": {"type": "string"}},
                },
                "target": {"$ref": "#/$defs/Target"},
                "priority": {"oneOf": [{"type": "integer"}, {"type": "string"}]},
            },
            "required": ["command"],
            "additionalProperties": False,
            "$defs": {
                "Target": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                }
            },
        },
        "strict": False,
    },
}

PLAIN_TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def _completion() -> dict:
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"},
            }
        ],
    }


def _sse() -> str:
    chunks = [
        {
            "id": "cmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        }
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return body + "data: [DONE]\n\n"


def _sent_tools(tools: list[dict], stream: bool) -> list[dict]:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        if stream:
            return httpx.Response(
                200, text=_sse(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=_completion())

    async def run() -> None:
        api = KimiAPI(
            "m",
            base_url="http://mock.invalid/v1",
            api_key="test",
            stream=stream,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        api.initialize()
        await api.generate(
            [ChatMessageUser(content="run ls")],
            convert_tools(tools),
            "auto",
            GenerateConfig(),
        )

    asyncio.run(run())
    assert len(captured) == 1
    return captured[0]["tools"]


@pytest.mark.parametrize("stream", [False, True], ids=["nostream", "stream"])
def test_tool_definitions_are_sent_unchanged(stream):
    sent = _sent_tools([EXEC_TOOL, PLAIN_TOOL], stream)
    assert sent == [EXEC_TOOL, PLAIN_TOOL]


def test_tools_without_raw_definition_use_default_conversion():
    tools = convert_tools([PLAIN_TOOL])
    tools[0].options = None
    api = KimiAPI("m", base_url="http://mock.invalid/v1", api_key="test")
    sent = api.tools_to_openai(tools)
    assert sent[0]["function"]["name"] == "read"
    assert sent[0]["function"]["parameters"]["properties"] == {
        "path": {"type": "string"}
    }
