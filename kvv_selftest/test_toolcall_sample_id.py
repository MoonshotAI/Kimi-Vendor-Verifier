"""Exercise single-record selection without sending any model requests."""

import json
import sys

import pytest

import eval as cli
from utils import load_dataset


@pytest.mark.parametrize("sample_id", [0, 42, "0042", "case-a", ""])
def test_select_one_record(tmp_path, sample_id):
    dataset = tmp_path / "cases.jsonl"
    rows = [
        {"id": value, "messages": [{"role": "user", "content": "question"}]}
        for value in [0, 42, "0042", "case-a", ""]
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    samples = load_dataset(str(dataset), sample_id=str(sample_id))

    assert [sample.id for sample in samples] == [sample_id]


def test_omitting_selector_preserves_all_ids(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        '{"id": 42, "messages": []}\n{"id": "0042", "messages": []}\n', encoding="utf-8"
    )
    assert [sample.id for sample in load_dataset(str(dataset))] == [42, "0042"]


def test_missing_id_does_not_match_literal_none(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text('{"messages": []}\n', encoding="utf-8")
    assert load_dataset(str(dataset), sample_id="None") == []


def test_empty_selector_does_not_run_every_sample(monkeypatch):
    args = [
        "eval.py", "kimi_toolcall", "--model", "kimi/test", "--max-tokens", "10",
        "--dataset", "cases.jsonl", "--sample-id", "",
    ]
    monkeypatch.setattr(sys, "argv", args)
    calls = []
    monkeypatch.setattr(cli, "eval", lambda *args, **kwargs: calls.append(kwargs))
    cli.main()
    assert calls[0]["task_args"] == {"dataset_path": "cases.jsonl", "sample_id": ""}
