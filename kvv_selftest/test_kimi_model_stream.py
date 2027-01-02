"""Offline tests: KimiAPI._stream_completion tool-call accumulation and ordering."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kimi_model


class _AsyncChunkStream:
    def __init__(self, chunks):
        self._iter = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _chunk(tool_calls, finish_reason=None):
    return SimpleNamespace(
        id="chatcmpl-1",
        created=1,
        model="kimi-k2",
        usage=None,
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=None,
                    reasoning_content=None,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish_reason,
            )
        ],
    )


def _tc(index, call_id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _run_stream(chunks):
    api = object.__new__(kimi_model.KimiAPI)
    api.model_name = "kimi-k2"

    async def _create(**_):
        return _AsyncChunkStream(chunks)

    api.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
    )
    return asyncio.run(api._stream_completion({}))


def test_stream_completion_concatenates_split_tool_names():
    chunks = [
        _chunk([_tc(0, call_id="call_0", name="get_", arguments='{"city":')]),
        _chunk([_tc(0, name="weather", arguments=' "Tokyo"}')]),
        _chunk([_tc(1, call_id="call_1", name="read", arguments="{")]),
        _chunk([_tc(1, name="_local")]),
        _chunk([_tc(1, name="_file", arguments='"path": "a.txt"}')], finish_reason="tool_calls"),
    ]

    completion = _run_stream(chunks)
    tool_calls = completion.choices[0].message.tool_calls
    assert [(tc.id, tc.function.name, tc.function.arguments) for tc in tool_calls] == [
        ("call_0", "get_weather", '{"city": "Tokyo"}'),
        ("call_1", "read_local_file", '{"path": "a.txt"}'),
    ]


def test_stream_completion_orders_tool_calls_by_integer_index():
    chunks = [
        # Out-of-order arrival and non-lexicographic IDs (call_z at index 0, call_a at index 1).
        _chunk([_tc(1, call_id="call_a", name="second", arguments='{"n": 1}')]),
        _chunk([_tc(0, call_id="call_z", name="first", arguments='{"n": 0}')]),
        # Multi-digit index ID ("functions.f:10" sorts before "functions.f:2" as string).
        _chunk([_tc(2, call_id="functions.f:2", name="third", arguments='{"n": 2}')]),
        _chunk(
            [_tc(10, call_id="functions.f:10", name="eleventh", arguments='{"n": 10}')],
            finish_reason="tool_calls",
        ),
    ]

    completion = _run_stream(chunks)
    tool_calls = completion.choices[0].message.tool_calls
    assert [(tc.id, tc.function.name) for tc in tool_calls] == [
        ("call_z", "first"),
        ("call_a", "second"),
        ("functions.f:2", "third"),
        ("functions.f:10", "eleventh"),
    ]


def test_stream_completion_preserves_single_chunk_tool_name():
    chunks = [
        _chunk([_tc(0, call_id="call_0", name="get_weather", arguments='{"city":')]),
        _chunk([_tc(0, name="", arguments=' "Paris"}')], finish_reason="tool_calls"),
    ]

    completion = _run_stream(chunks)
    tool_calls = completion.choices[0].message.tool_calls
    assert [(tc.id, tc.function.name, tc.function.arguments) for tc in tool_calls] == [
        ("call_0", "get_weather", '{"city": "Paris"}'),
    ]
