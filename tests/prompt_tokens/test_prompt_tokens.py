"""Prompt token groundtruth tests.

Each loaded JSONL case in ``testdata/prompt_token_cases`` contains a chat
completion request and an ``expected_prompt_tokens`` baseline. The test sends
every case with ``stream=true`` and accepts the returned
``usage.prompt_tokens`` when it is between the expected value and three tokens
above it, inclusive. Local image fixtures are resized and encoded as base64
data URLs immediately before the request.
"""

from __future__ import annotations

import base64
import json
from copy import deepcopy
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs, unquote, urlsplit

import openai
from PIL import Image
import pytest

from tests.helper import TOKEN_PARAM


CASE_DIR = Path(__file__).parents[2] / "testdata" / "prompt_token_cases"
CASE_PATHS = (CASE_DIR / "cases.jsonl", CASE_DIR / "vision_cases.jsonl")
IMAGE_FIXTURE_DIR = CASE_DIR / "images"
MAX_IMAGE_DIMENSION = 4096
MAX_PROMPT_TOKEN_OVERCOUNT = 3

STANDARD_PARAMS = {
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "n",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "seed",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "reasoning_effort",
    "user",
    "stream_options",
}


def _load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"case file not found: {path}")
    cases: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            record["_line"] = line_number
            _rename_token_param(record)
            cases.append(record)
    return cases


def _rename_token_param(record: dict[str, Any]) -> None:
    """Case files are authored with ``max_tokens``; rename it to the
    configured wire parameter (``KVV_TOKEN_PARAM``) at load time so both
    spellings never appear in the same request."""
    if TOKEN_PARAM == "max_tokens":
        return
    request = record.get("request")
    if isinstance(request, dict) and "max_tokens" in request:
        request.setdefault(TOKEN_PARAM, request.pop("max_tokens"))


CASES = [case for path in CASE_PATHS for case in _load_cases(path)]
CASE_IDS = [case["id"] for case in CASES]
if len(CASE_IDS) != len(set(CASE_IDS)):
    duplicates = sorted(
        case_id for case_id in set(CASE_IDS) if CASE_IDS.count(case_id) > 1
    )
    raise ValueError(f"duplicate prompt-token case id(s): {', '.join(duplicates)}")


def _positive_dimension(query: dict[str, list[str]], name: str) -> int:
    values = query.get(name, [])
    if len(values) != 1 or not values[0].isdigit():
        raise ValueError(f"image fixture {name} must be one positive integer")
    value = int(values[0])
    if not 1 <= value <= MAX_IMAGE_DIMENSION:
        raise ValueError(
            f"image fixture {name} must be between 1 and {MAX_IMAGE_DIMENSION}"
        )
    return value


@lru_cache(maxsize=64)
def _image_fixture_data_url(url: str) -> str:
    """Resolve a fixture URL, resize its image, and return a PNG data URL."""
    parsed = urlsplit(url)
    if (
        parsed.scheme != "fixture"
        or not parsed.netloc
        or parsed.path
        or parsed.fragment
    ):
        raise ValueError(f"invalid image fixture URL: {url!r}")

    query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
    if set(query) != {"width", "height"}:
        raise ValueError("image fixture URL requires only width and height")
    width = _positive_dimension(query, "width")
    height = _positive_dimension(query, "height")

    fixture_root = IMAGE_FIXTURE_DIR.resolve()
    fixture_path = (fixture_root / unquote(parsed.netloc)).resolve()
    if not fixture_path.is_relative_to(fixture_root) or not fixture_path.is_file():
        raise ValueError(f"image fixture not found: {parsed.netloc!r}")

    with Image.open(fixture_path) as source:
        if source.format != "PNG":
            raise ValueError(f"image fixture must be a PNG: {parsed.netloc!r}")
        image = source.convert("RGB").resize(
            (width, height),
            resample=Image.Resampling.NEAREST,
        )
        buffer = BytesIO()
        image.save(buffer, format="PNG")

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _materialize_image_fixtures(value: Any) -> Any:
    """Copy a request while replacing local image URLs with base64 data URLs."""
    if isinstance(value, dict):
        result = {
            key: _materialize_image_fixtures(item) for key, item in value.items()
        }
        if result.get("type") == "image_url":
            image_url = result.get("image_url")
            if isinstance(image_url, dict):
                url = image_url.get("url")
                if isinstance(url, str) and url.startswith("fixture://"):
                    image_url["url"] = _image_fixture_data_url(url)
        return result
    if isinstance(value, list):
        return [_materialize_image_fixtures(item) for item in value]
    return value


def _get_field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _prompt_tokens_are_acceptable(*, expected: int, actual: int) -> bool:
    return expected <= actual <= expected + MAX_PROMPT_TOKEN_OVERCOUNT


def _extract_stream_prompt_tokens(stream: Any) -> tuple[int | None, str]:
    """Read usage.prompt_tokens from a streaming response."""
    chunk_count = 0
    for chunk in stream:
        chunk_count += 1
        usages = [
            _get_field(choice, "usage")
            for choice in _get_field(chunk, "choices") or []
        ]
        usages.append(_get_field(chunk, "usage"))
        usage = next((item for item in usages if item is not None), None)
        if usage is None:
            continue
        prompt_tokens = _get_field(usage, "prompt_tokens")
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
            return prompt_tokens, f"usage read from stream ({chunk_count} chunk(s))"
        return None, f"stream usage.prompt_tokens is not an integer: {prompt_tokens!r}"
    return None, f"stream ended without usage ({chunk_count} chunk(s))"


def _truncate(value: str, limit: int = 500) -> str:
    value = value.replace("\n", "\\n")
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _error_message(exc: openai.APIStatusError) -> str:
    parts = [str(exc)]
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            parts.append(response.text)
        except Exception:
            pass
    return "\n".join(part for part in parts if part)


def _opensource_expected_prompt_tokens(expected: int) -> int:
    """Adjust the tokenism groundtruth for open-source (vLLM) serving.

    Systematic, measured deltas against the platform tokenism:

    +3   tokenism reports prompt = total - pending, where "pending" is the
         trailing 3-token channel-open marker of the generation prefix
         (<|open|> + response/think + <|sep|>); vLLM counts every token sent.

    Images need no extra offset: vLLM PR #69584 removed the newline inserted
    after each K3 image placeholder and preserves content-part order.
    https://github.com/vllm-project/vllm/pull/69584

    (The +38 delta for vLLM's implicit tool_choice="none" internal message
    was retired: vLLM now drops an unexplicitly-provided tool_choice from
    K3's template kwargs, matching the platform -- serve/vllm branch
    wzt/k3-tools-responseformat-fixes.)
    """
    return expected + 3


@pytest.mark.parametrize(
    ("actual", "accepted"),
    [
        (99, False),
        (100, True),
        (103, True),
        (104, False),
    ],
)
def test_prompt_token_tolerance_boundaries(actual: int, accepted: bool) -> None:
    assert (
        _prompt_tokens_are_acceptable(expected=100, actual=actual) is accepted
    )


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_prompt_tokens_match_groundtruth(
    client: openai.Client,
    model: str,
    think_mode: str,
    case: dict[str, Any],
) -> None:
    """A single prompt-token groundtruth case."""
    request = _materialize_image_fixtures(case["request"])
    request.pop("stream", None)

    if think_mode == "opensource":
        # vLLM usage in streaming responses explicit.
        request["stream_options"] = {
            **(request.get("stream_options") or {}),
            "include_usage": True,
        }

    extra_body = {
        key: request.pop(key)
        for key in list(request)
        if key not in STANDARD_PARAMS
    }

    kwargs: dict[str, Any] = {
        "model": model,
        "stream": True,
        **request,
    }
    # stream=true must also request usage explicitly; otherwise some deployments
    # omit the usage chunk and gateways fall back to their own tokenism count,
    # which makes prompt_tokens unverifiable against the groundtruth.
    kwargs["stream_options"] = {
        **(kwargs.get("stream_options") or {}),
        "include_usage": True,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    try:
        stream = client.chat.completions.create(**kwargs)
    except (
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.APIStatusError,
        TimeoutError,
    ) as exc:
        pytest.fail(f"infrastructure/API error for case {case['id']}: {_error_message(exc) if hasattr(exc, 'response') else exc}")

    actual, message = _extract_stream_prompt_tokens(stream)
    expected = case["expected_prompt_tokens"]
    if think_mode == "opensource":
        expected = _opensource_expected_prompt_tokens(expected)

    assert actual is not None, (
        f"case {case['id']}: could not read prompt_tokens: {message}"
    )
    allowed_max = expected + MAX_PROMPT_TOKEN_OVERCOUNT
    assert _prompt_tokens_are_acceptable(expected=expected, actual=actual), (
        f"case {case['id']}: prompt_tokens outside accepted range: "
        f"got {actual}, expected [{expected}, {allowed_max}] "
        f"(diff {actual - expected:+d})"
    )


@pytest.mark.parametrize("think_mode", ["kimi", "opensource"])
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_prompt_token_groundtruth_accepts_reference_usage(
    monkeypatch: pytest.MonkeyPatch, think_mode: str, case: dict[str, Any]
) -> None:
    """Reference usage passes for text and images without a vendor endpoint."""
    # Image encoding does not affect the expected count. Keep fixture URLs to
    # avoid resizing images in this offline check, while still copying requests.
    monkeypatch.setattr(__name__ + "._materialize_image_fixtures", deepcopy)
    client = Mock()
    actual = case["expected_prompt_tokens"] + (3 if think_mode == "opensource" else 0)
    client.chat.completions.create.return_value = [{"usage": {"prompt_tokens": actual}}]

    test_prompt_tokens_match_groundtruth(client, "reference-model", think_mode, case)
