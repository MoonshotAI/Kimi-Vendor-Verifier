import asyncio
from types import SimpleNamespace

import pytest

from beam.beam_generate import (
    PROBING_TEMPLATE,
    build_request_messages,
    generate_one,
    render_plain_text,
)


class CharacterTokenizer:
    def encode(self, text):
        return text


def test_chat_budget_includes_message_overhead_and_probing_question():
    history = [
        {"role": "user", "content": "A"},
        {"role": "assistant", "content": "B"},
        {"role": "user", "content": "C"},
        {"role": "assistant", "content": "D"},
    ]
    question = "What happened?"
    probing_text = PROBING_TEMPLATE.format(question=question)
    budget = len(probing_text) + 2 + 3 * 17

    messages = build_request_messages(
        {"messages": history, "question": question}, CharacterTokenizer(), budget,
    )

    assert messages == history[-2:] + [{"role": "user", "content": probing_text}]


def test_chat_budget_checks_the_probing_question_without_history():
    question = "What happened?"
    probing_text = PROBING_TEMPLATE.format(question=question)

    with pytest.raises(ValueError, match="probing question"):
        build_request_messages(
            {"messages": [], "question": question},
            CharacterTokenizer(),
            len(probing_text) + 16,
        )


def test_chat_budget_accepts_custom_message_overhead():
    history = [{"role": "user", "content": "A"}]
    question = "What happened?"
    probing_text = PROBING_TEMPLATE.format(question=question)

    messages = build_request_messages(
        {"messages": history, "question": question},
        CharacterTokenizer(),
        len(probing_text) + 1,
        chat_message_overhead=0,
    )

    assert messages == history + [{"role": "user", "content": probing_text}]


def test_plain_text_budget_measures_the_rendered_content():
    history = [{"role": "user", "content": "Hello"}]
    question = "What happened?"
    prompt = render_plain_text(history, PROBING_TEMPLATE.format(question=question))

    messages = build_request_messages(
        {"messages": history, "question": question},
        CharacterTokenizer(),
        len(prompt),
        plain_text=True,
    )

    assert messages == [{"role": "user", "content": prompt}]


def test_generation_records_an_over_budget_question_without_calling_the_client():
    doc = {
        "chat_id": "chat",
        "question_type": "retrieval",
        "question_index": 0,
        "question": "What happened?",
        "gold_answer": "Example",
        "rubric": [],
        "messages": [],
    }
    args = SimpleNamespace(
        _tokenizer=CharacterTokenizer(),
        _max_content_tokens=16,
        plain_text=False,
        chat_message_overhead=17,
    )

    row = asyncio.run(generate_one(None, doc, args, {}))

    assert row["response"] == ""
    assert "probing question" in row["error"]
