import sys
from unittest.mock import AsyncMock

import pytest

from beam import beam_generate, beam_judge


@pytest.mark.parametrize(
    ("cli", "required_args"),
    [
        (
            beam_generate,
            [
                "--model",
                "test",
                "--base-url",
                "http://example.invalid",
                "--api-key",
                "test",
                "--tokenizer=",
            ],
        ),
        (
            beam_judge,
            [
                "--answers",
                "answers.jsonl",
                "--judge-model",
                "test",
                "--judge-base-url",
                "http://example.invalid",
                "--judge-api-key",
                "test",
            ],
        ),
    ],
    ids=["generate", "judge"],
)
@pytest.mark.parametrize("concurrency", [0, -1])
def test_rejects_non_positive_concurrency(
    cli, required_args, concurrency, monkeypatch, capsys
):
    monkeypatch.setattr(
        sys, "argv", [cli.__name__, *required_args, f"--concurrency={concurrency}"]
    )
    run = AsyncMock()
    monkeypatch.setattr(cli, "run", run)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    assert "--concurrency must be at least 1" in capsys.readouterr().err
    run.assert_not_called()
