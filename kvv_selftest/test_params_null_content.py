"""Offline regression test for null assistant content in tests/params/test_params.py."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.params.test_params import _make_request


class _StubClient:
    def __init__(self, content: str | None, reasoning_content: str | None = None) -> None:
        self.calls: list[dict] = []
        self._content = content
        self._reasoning_content = reasoning_content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(
            content=self._content,
            reasoning_content=self._reasoning_content,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_make_request_accepts_null_content_in_thinking_mode() -> None:
    client = _StubClient(content=None, reasoning_content="Thinking...")
    success, msg = _make_request(
        client,
        model="kimi-k3",
        thinking=True,
        think_mode="kimi",
        extra_params={"temperature": 0.6},
    )
    assert success is True, msg
    assert msg == "OK: "
    assert len(client.calls) == 1
    assert client.calls[0]["temperature"] == 0.6


def test_make_request_truncates_non_empty_content() -> None:
    client = _StubClient(content="x" * 80)
    success, msg = _make_request(
        client,
        model="kimi-k3",
        thinking=False,
        think_mode="kimi",
    )
    assert success is True, msg
    assert msg == f"OK: {'x' * 50}"
