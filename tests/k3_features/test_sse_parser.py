"""Offline regression tests for the raw HTTP streaming response parser."""

import json

import pytest

from .conftest import _parse_sse


@pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"], ids=["nel", "ls", "ps"])
@pytest.mark.parametrize("field", ["content", "reasoning_content", "tool_calls"])
def test_parse_sse_preserves_unicode_in_json_strings(
    line_ending: str, separator: str, field: str
) -> None:
    text = f"before{separator}after"
    if field == "tool_calls":
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "function": {
                        "arguments": json.dumps({"text": text}, ensure_ascii=False)
                    },
                }
            ]
        }
    else:
        delta = {field: text}
    chunk = {"choices": [{"index": 0, "delta": delta}]}
    # Send the actual Unicode character, rather than its JSON escape sequence.
    data = json.dumps(chunk, ensure_ascii=False)
    assert separator in data
    assert json.loads(data) == chunk
    body = f"data: {data}{line_ending}{line_ending}data: [DONE]{line_ending}{line_ending}"

    assert list(_parse_sse(body)) == [chunk]


@pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
def test_parse_sse_keeps_event_order_and_stops_at_done(line_ending: str) -> None:
    body = line_ending.join(
        [
            ": keepalive",
            "event: message",
            'data: {"id": "first"}',
            "",
            'data: {"id": "second"}',
            "",
            "data: [DONE]",
            "",
            'data: {"id": "after-done"}',
            "",
        ]
    )

    assert list(_parse_sse(body)) == [{"id": "first"}, {"id": "second"}]


def test_parse_sse_rejects_malformed_json() -> None:
    with pytest.raises(json.JSONDecodeError):
        list(_parse_sse('data: {"content":"unterminated}\n\n'))
