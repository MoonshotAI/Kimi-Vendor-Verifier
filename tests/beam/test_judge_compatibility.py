"""Regression tests for judge identity in resumable BEAM score files."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from beam import beam_judge


@pytest.fixture
def judge_endpoint(monkeypatch):
    requests = []

    class MockCompletions:
        async def create(self, **kwargs):
            requests.append(kwargs)
            score = 1 if kwargs["model"] == "judge-a" else 0
            message = SimpleNamespace(content=json.dumps({"score": score}))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class MockAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=MockCompletions(),
            )

    monkeypatch.setattr(beam_judge, "AsyncOpenAI", MockAsyncOpenAI)
    yield "https://mock.invalid/v1", requests


def make_args(tmp_path, base_url, model, limit=0):
    answers = tmp_path / "answers.jsonl"
    answers.write_text(
        "".join(
            json.dumps(
                {
                    "chat_id": "chat",
                    "question_type": "information_extraction",
                    "question_index": index,
                    "question": f"Question {index}?",
                    "rubric": ["The answer is correct."],
                    "response": f"Answer {index}",
                    "completion_id": f"answer-{index}",
                }
            )
            + "\n"
            for index in range(2)
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(
        answers=str(answers),
        output=str(tmp_path / "scores.jsonl"),
        judge_model=model,
        judge_base_url=base_url,
        judge_api_key="mock-api-key",
        judge_reasoning_effort="",
        judge_max_tokens=16,
        judge_temperature=0.3,
        concurrency=1,
        max_retries=1,
        timeout=5,
        limit=limit,
        fail_on_errors=False,
    )


def run(args):
    asyncio.run(beam_judge.run(args))


def test_same_judge_resumes_and_preserves_summary(tmp_path, judge_endpoint, capsys):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a", limit=1)

    run(args)
    assert len(requests) == 1

    args.limit = 0
    run(args)
    assert len(requests) == 2
    assert "overall: 1.0000" in capsys.readouterr().out
    score_text = (tmp_path / "scores.jsonl").read_text(encoding="utf-8")
    assert "mock-api-key" not in score_text
    assert all(
        json.loads(line)["judge_model"] == "judge-a"
        for line in score_text.splitlines()
    )

    run(args)
    assert len(requests) == 2


def test_fresh_run_contains_only_the_selected_judges_scores(
    tmp_path, judge_endpoint, capsys,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-b", limit=1)

    run(args)
    args.limit = 0
    run(args)

    saved = [
        json.loads(line)
        for line in (tmp_path / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["score"] for record in saved] == [0, 0]
    assert len(requests) == 2
    assert "overall: 0.0000" in capsys.readouterr().out


def test_different_judge_is_rejected_without_changing_existing_scores(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a", limit=1)
    run(args)
    score_path = tmp_path / "scores.jsonl"
    original_bytes = score_path.read_bytes()

    args.limit = 0
    args.judge_model = "judge-b"
    with pytest.raises(SystemExit) as exc_info:
        run(args)

    message = str(exc_info.value)
    assert "`judge-a`" in message
    assert "`judge-b`" in message
    assert "new `--output` path" in message
    assert score_path.read_bytes() == original_bytes
    assert len(requests) == 1


def test_different_judge_with_new_output_keeps_results_separate(
    tmp_path, judge_endpoint, capsys,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a", limit=1)
    run(args)
    original_path = tmp_path / "scores.jsonl"
    original_bytes = original_path.read_bytes()

    args.judge_model = "judge-b"
    args.output = str(tmp_path / "scores-judge-b.jsonl")
    run(args)

    judge_b_records = [
        json.loads(line)
        for line in (tmp_path / "scores-judge-b.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["judge_model"] for record in judge_b_records] == ["judge-b"]
    assert [record["score"] for record in judge_b_records] == [0]
    assert original_path.read_bytes() == original_bytes
    assert len(requests) == 2
    assert "overall: 0.0000" in capsys.readouterr().out


def test_legacy_scores_without_judge_metadata_are_rejected_without_changes(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a")
    score_path = tmp_path / "scores.jsonl"
    legacy = {
        "chat_id": "chat",
        "question_type": "information_extraction",
        "question_index": 0,
        "score": 1.0,
        "completion_id": "answer-0",
        "judge_errors": 0,
    }
    score_path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    original_bytes = score_path.read_bytes()

    with pytest.raises(SystemExit) as exc_info:
        run(args)

    assert "does not contain valid judge model metadata" in str(exc_info.value)
    assert "--output" in str(exc_info.value)
    assert "path" in str(exc_info.value)
    assert score_path.read_bytes() == original_bytes
    assert len(requests) == 0


def write_score_records(path, records):
    path.write_bytes(
        b"".join(json.dumps(record).encode("utf-8") + b"\n" for record in records)
    )


def assert_resume_refused_without_side_effects(args, score_path, requests):
    original_bytes = score_path.read_bytes()
    with pytest.raises(SystemExit) as exc_info:
        run(args)
    message = str(exc_info.value)
    assert "Cannot resume" in message
    assert "--output" in message and "path" in message
    assert score_path.read_bytes() == original_bytes
    assert requests == []
    return message


def test_mixed_judges_on_duplicate_key_are_detected_before_key_collapse(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-b")
    score_path = tmp_path / "scores.jsonl"
    write_score_records(
        score_path,
        [
            {"chat_id": "chat", "question_type": "x", "question_index": 0,
             "score": 1, "judge_model": "judge-a"},
            {"chat_id": "chat", "question_type": "x", "question_index": 0,
             "score": 0, "judge_model": "judge-b"},
        ],
    )

    message = assert_resume_refused_without_side_effects(args, score_path, requests)
    assert "`judge-a`" in message
    assert "`judge-b`" in message


def test_missing_metadata_is_detected_even_when_later_duplicate_has_it(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a")
    score_path = tmp_path / "scores.jsonl"
    write_score_records(
        score_path,
        [
            {"chat_id": "chat", "question_type": "x", "question_index": 0,
             "score": 1},
            {"chat_id": "chat", "question_type": "x", "question_index": 0,
             "score": 1, "judge_model": "judge-a"},
        ],
    )

    assert_resume_refused_without_side_effects(args, score_path, requests)


@pytest.mark.parametrize("saved_model", [None, "", 7, [], {}])
def test_invalid_saved_judge_metadata_is_rejected(
    tmp_path, judge_endpoint, saved_model,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a")
    score_path = tmp_path / "scores.jsonl"
    write_score_records(
        score_path,
        [{"chat_id": "chat", "question_type": "x", "question_index": 0,
          "score": 1, "judge_model": saved_model}],
    )

    assert_resume_refused_without_side_effects(args, score_path, requests)


@pytest.mark.parametrize("current_model", [None, "", 7, [], {}])
def test_invalid_current_judge_name_is_rejected_before_output_access(
    tmp_path, judge_endpoint, current_model,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, current_model)
    score_path = tmp_path / "scores.jsonl"
    score_path.write_bytes(b"")

    with pytest.raises(SystemExit) as exc_info:
        run(args)

    assert "current judge model must be a non-empty string" in str(exc_info.value)
    assert "new --output path" in str(exc_info.value)
    assert score_path.read_bytes() == b""
    assert requests == []


def test_empty_existing_output_and_first_run_are_allowed(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a")
    score_path = tmp_path / "scores.jsonl"
    score_path.write_bytes(b"")

    run(args)
    assert len(requests) == 2
    assert len(score_path.read_text(encoding="utf-8").splitlines()) == 2

    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    fresh_args = make_args(fresh_dir, base_url, "judge-a")
    run(fresh_args)
    assert len(requests) == 4


def test_corrupted_utf8_tail_cannot_hide_incompatible_judge(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-b")
    score_path = tmp_path / "scores.jsonl"
    prefix = (
        json.dumps(
            {"chat_id": "chat", "question_type": "x", "question_index": 0,
             "score": 1, "judge_model": "judge-a"}
        ).encode("utf-8")
        + b"\n"
    )
    score_path.write_bytes(prefix + b'{"judge_model":"judge-\xe4')

    assert_resume_refused_without_side_effects(args, score_path, requests)


def test_unreadable_nonempty_output_is_not_treated_as_a_fresh_checkpoint(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a")
    score_path = tmp_path / "scores.jsonl"
    score_path.write_bytes(b'{"judge_model":"judge-a"')

    assert_resume_refused_without_side_effects(args, score_path, requests)


def test_unreadable_interior_record_is_not_skipped_during_compatibility_check(
    tmp_path, judge_endpoint,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a")
    score_path = tmp_path / "scores.jsonl"
    first = json.dumps(
        {"chat_id": "chat", "question_type": "x", "question_index": 0,
         "score": 1, "judge_model": "judge-a"}
    ).encode("utf-8")
    second = json.dumps(
        {"chat_id": "chat", "question_type": "x", "question_index": 1,
         "score": 1, "judge_model": "judge-a"}
    ).encode("utf-8")
    score_path.write_bytes(first + b"\n{broken record}\n" + second + b"\n")

    assert_resume_refused_without_side_effects(args, score_path, requests)


@pytest.mark.parametrize("tail_kind", ["incomplete-json", "valid-json-no-newline"])
def test_unsafe_jsonl_tail_is_rejected_before_scoring(
    tmp_path, judge_endpoint, tail_kind,
):
    base_url, requests = judge_endpoint
    args = make_args(tmp_path, base_url, "judge-a")
    score_path = tmp_path / "scores.jsonl"
    completed = {
        "chat_id": "chat",
        "question_type": "information_extraction",
        "question_index": 0,
        "score": 1,
        "completion_id": "answer-0",
        "judge_errors": 0,
        "judge_model": "judge-a",
    }
    completed_line = json.dumps(completed).encode("utf-8")
    if tail_kind == "incomplete-json":
        score_path.write_bytes(
            completed_line + b"\n{" + b'"chat_id":"chat","question_index":'
        )
    else:
        score_path.write_bytes(completed_line)

    assert_resume_refused_without_side_effects(args, score_path, requests)
