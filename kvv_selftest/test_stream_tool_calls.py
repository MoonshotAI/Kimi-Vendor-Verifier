"""Offline tests: streamed tool calls must match the non-streaming response.

KimiAPI(stream=True) rebuilds a ChatCompletion from SSE chunks. The rebuilt
tool calls must keep the order the server produced them in, and deltas that
omit ``index`` must not be dropped. No endpoint is contacted; KimiAPI runs
against an httpx mock transport.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
from inspect_ai.model import ChatMessageUser, GenerateConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kimi_model import KimiAPI


def _chunk(tool_calls: list[dict] | None, finish_reason: str | None = None) -> dict:
    return {
        "id": "cmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": tool_calls} if tool_calls else {},
                "finish_reason": finish_reason,
            }
        ],
    }


def _stream_tool_calls(chunks: list[dict]) -> list:
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    body += "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    async def run():
        api = KimiAPI(
            "m",
            base_url="http://mock.invalid/v1",
            api_key="test",
            stream=True,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        api.initialize()
        output, _ = await api.generate(
            [ChatMessageUser(content="go")], [], "auto", GenerateConfig()
        )
        return output.message.tool_calls or []

    return asyncio.run(run())


def _call(index: int | None, call_id: str | None, name: str | None, arguments: str) -> dict:
    tool_call: dict = {"type": "function", "function": {"arguments": arguments}}
    if index is not None:
        tool_call["index"] = index
    if call_id is not None:
        tool_call["id"] = call_id
    if name is not None:
        tool_call["function"]["name"] = name
    return tool_call


def test_parallel_calls_keep_stream_index_order():
    # Kimi-style ids sort differently as strings than by index.
    chunks = [
        _chunk([_call(0, "functions.read:0", "read", '{"path":"a"}')]),
        _chunk([_call(1, "functions.bash:1", "bash", '{"command":"ls"}')]),
        _chunk(None, "tool_calls"),
    ]
    calls = _stream_tool_calls(chunks)
    assert [call.function for call in calls] == ["read", "bash"]


def test_more_than_ten_parallel_calls_keep_order():
    chunks = [
        _chunk([_call(i, f"functions.bash:{i}", "bash", json.dumps({"i": i}))])
        for i in range(12)
    ]
    chunks.append(_chunk(None, "tool_calls"))
    calls = _stream_tool_calls(chunks)
    assert [call.arguments["i"] for call in calls] == list(range(12))


def test_calls_without_ids_keep_order():
    # Without ids the model layer generates random uuids; order must still
    # follow the stream.
    chunks = [_chunk([_call(i, None, f"tool{i}", "{}")]) for i in range(6)]
    chunks.append(_chunk(None, "tool_calls"))
    calls = _stream_tool_calls(chunks)
    assert [call.function for call in calls] == [f"tool{i}" for i in range(6)]


def test_deltas_without_index_are_not_dropped():
    chunks = [
        _chunk([_call(None, "call_1", "bash", "")]),
        _chunk([_call(None, None, None, '{"command":')]),
        _chunk([_call(None, None, None, '"ls"}')]),
        _chunk([_call(None, "call_2", "read", '{"path":"a"}')]),
        _chunk(None, "tool_calls"),
    ]
    calls = _stream_tool_calls(chunks)
    assert [(call.id, call.function, call.arguments) for call in calls] == [
        ("call_1", "bash", {"command": "ls"}),
        ("call_2", "read", {"path": "a"}),
    ]
