import json
import runpy
from pathlib import Path

import httpx
import openai
import pytest

PARAM_SUITE = Path(__file__).resolve().parents[1] / "tests" / "params" / "test_params.py"


def completion():
    return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})


@pytest.mark.parametrize("think_mode", ["kimi", "opensource"])
def test_parameter_suite_accepts_a_compliant_k3_endpoint(monkeypatch, think_mode):
    monkeypatch.setenv("ENABLE_THINKING_EFFORT", "true")
    suite = runpy.run_path(str(PARAM_SUITE))
    assert suite["THINKING_MODES"] == [True]
    temperatures = []

    def respond(request):
        payload = json.loads(request.content)
        if payload["model"] != "vendor-model" or payload.get("reasoning_effort") != "max":
            return httpx.Response(400, json={"error": {"message": "expected K3 request"}})
        if "thinking" in payload or "chat_template_kwargs" in payload:
            return httpx.Response(400, json={"error": {"message": "unexpected thinking switch"}})
        if "temperature" in payload:
            value = payload["temperature"]
            temperatures.append(value)
            if value != 1.0:
                return httpx.Response(400, json={"error": {"message": "expected temperature 1.0"}})
        wrong_values = {"top_p": 0.8, "presence_penalty": 0.5, "frequency_penalty": 0.5, "n": 2}
        if any(payload.get(name) == value for name, value in wrong_values.items()):
            return httpx.Response(400, json={"error": {"message": "non-default parameter"}})
        return completion()

    with openai.OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        suite["test_no_param_succeeds"](client, "vendor-model", True, think_mode)
        suite["test_default_param_accepted"](client, "vendor-model", True, think_mode)
        for param in suite["IMMUTABLE_PARAMS"]:
            suite["test_wrong_param_rejected"](client, "vendor-model", True, think_mode, param)

    assert 1.0 in temperatures
    assert 0.6 in temperatures
    assert 0.0 in temperatures


def test_parameter_suite_keeps_legacy_thinking_modes(monkeypatch):
    monkeypatch.setenv("ENABLE_THINKING_EFFORT", "false")
    suite = runpy.run_path(str(PARAM_SUITE))
    assert suite["THINKING_MODES"] == [False, True]
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        return completion()

    with openai.OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        for thinking in suite["THINKING_MODES"]:
            suite["test_no_param_succeeds"](client, "vendor-model", thinking, "kimi")

    assert [payload["thinking"] for payload in payloads] == [
        {"type": "disabled"}, {"type": "enabled"}
    ]
    assert all("reasoning_effort" not in payload for payload in payloads)
