from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import APIConnectionError, BadRequestError, InternalServerError

import verify_params


@pytest.mark.parametrize(
    ("error_type", "status_code", "expected_passed", "expected_message"),
    [
        (BadRequestError, 400, True, "correctly rejected"),
        (InternalServerError, 503, False, "InternalServerError"),
        (APIConnectionError, None, False, "APIConnectionError"),
    ],
)
def test_wrong_value_requires_a_bad_request(
    error_type, status_code, expected_passed, expected_message
):
    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    error_detail = "sample service detail"
    if status_code is None:
        error = error_type(message=error_detail, request=request)
    else:
        response = httpx.Response(status_code, request=request)
        error = error_type(error_detail, response=response, body=None)
    client = Mock()
    client.chat.completions.create.side_effect = error

    passed, message = verify_params.test_param_rejected(
        client, "demo", False, verify_params.IMMUTABLE_PARAMS[0]
    )

    assert passed is expected_passed
    assert expected_message in message
    assert error_detail not in message


def test_wrong_value_is_accepted_when_successful_response_has_no_text():
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content=None))
    ]

    passed, message = verify_params.test_param_rejected(
        client, "demo", False, verify_params.IMMUTABLE_PARAMS[0]
    )

    assert not passed
    assert "should be rejected" in message
