"""Вопросы о цели и задачах доходят до модели. Фильтр по фразам снят."""

import json
from typing import Any

import pytest

from rag import agent
from rag.agent import answer, refusal_message

Q04 = "Какие задачи решает внутренний государственный аудит?"
EFFICIENCY = "Какова цель аудита эффективности?"
OUT_OF_SCOPE = "Какой налог на прибыль у ИП в 2026 году?"


def _chunk() -> dict[str, Any]:
    return {
        "text": "нерелевантный фрагмент без дословной формулировки нормы",
        "document_id": "D1",
        "source": "D1",
        "section_type": "article",
        "section_title": "Статья 1",
        "part": "",
        "chapter": "",
        "article": "1",
        "articles": "1",
        "distance": 0.2,
    }


class _Completions:
    def __init__(self, calls: list[dict[str, Any]], content: str) -> None:
        self._calls = calls
        self._content = content

    def create(self, **kwargs: Any) -> Any:
        self._calls.append(kwargs)
        message = type("Message", (), {"content": self._content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice], "usage": None})()


def _install(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    monkeypatch.setattr(
        "rag.agent.retrieve_chunks",
        lambda **kwargs: ([_chunk()], ["doc=D1"]),
    )
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type(
            "Client",
            (),
            {"chat": type("Chat", (), {"completions": _Completions(calls, content)})()},
        )(),
    )
    return calls


def test_purpose_filter_removed() -> None:
    assert not hasattr(agent, "_has_direct_purpose_statement")


@pytest.mark.parametrize("question", [EFFICIENCY, Q04])
def test_purpose_and_task_questions_reach_generation(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
) -> None:
    calls = _install(
        monkeypatch,
        json.dumps(
            {
                "answer": "Ответ модели.",
                "refused": False,
                "used_source_ids": ["S1"],
            },
            ensure_ascii=False,
        ),
    )

    result = answer(question, strategy="structure_aware", top_k=3)

    assert len(calls) == 1
    assert result["refused"] is False
    assert result["answer"] == "Ответ модели."
    assert agent.last_pipeline_trace()["generated_text"]


def test_out_of_scope_refusal_comes_from_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install(
        monkeypatch,
        json.dumps(
            {
                "answer": "Ставка налога здесь не указана.",
                "refused": True,
                "used_source_ids": [],
            },
            ensure_ascii=False,
        ),
    )

    result = answer(OUT_OF_SCOPE, strategy="structure_aware", top_k=3)

    assert len(calls) == 1
    assert result["refused"] is True
    assert result["answer"] == refusal_message("ru")
    assert result["sources"] == []
