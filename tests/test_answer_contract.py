"""Контракт JSON-ответа модели. OpenAI и Chroma не вызываются."""

import json
from typing import Any

import pytest

from rag.agent import answer, refusal_message

QUESTION = "Какие документы принимаются по результатам?"
RU_REFUSAL = refusal_message("ru")


def _chunk(document_id: str, text: str, distance: float) -> dict[str, Any]:
    return {
        "text": text,
        "document_id": document_id,
        "source": document_id,
        "section_type": "article",
        "section_title": "Статья 1",
        "part": "",
        "chapter": "",
        "article": "1",
        "articles": "1",
        "distance": distance,
    }


CHUNKS = [
    _chunk("D1", "первый фрагмент", 0.1),
    _chunk("D2", "второй фрагмент", 0.4),
]


class _Completions:
    def __init__(self, content: str) -> None:
        self._content = content

    def create(self, **kwargs: Any) -> Any:
        message = type("Message", (), {"content": self._content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice], "usage": None})()


class _Chat:
    def __init__(self, content: str) -> None:
        self.completions = _Completions(content)


class _Client:
    def __init__(self, content: str) -> None:
        self.chat = _Chat(content)


def _ask(monkeypatch: pytest.MonkeyPatch, payload: str) -> dict[str, Any]:
    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    monkeypatch.setattr(
        "rag.agent.retrieve_chunks",
        lambda **kwargs: (CHUNKS, ["doc=D1"]),
    )
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: _Client(payload),
    )
    return answer(QUESTION, strategy="structure_aware", top_k=3)


def test_broken_json_is_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _ask(monkeypatch, "это не json")

    assert result["refused"] is True
    assert result["answer"] == RU_REFUSAL
    assert result["sources"] == []
    assert result["used_source_ids"] == []


def test_missing_answer_is_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _ask(
        monkeypatch,
        json.dumps({"refused": False, "used_source_ids": ["S1"]}),
    )

    assert result["refused"] is True
    assert result["answer"] == RU_REFUSAL
    assert result["sources"] == []


def test_model_refusal_uses_fixed_phrase(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _ask(
        monkeypatch,
        json.dumps(
            {
                "answer": "Свободный текст модели, которого не должно быть в ответе.",
                "refused": True,
                "used_source_ids": ["S1"],
            },
            ensure_ascii=False,
        ),
    )

    assert result["refused"] is True
    assert result["answer"] == RU_REFUSAL
    assert "Свободный текст" not in result["answer"]
    assert result["sources"] == []


def test_answer_without_source_ids_is_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _ask(
        monkeypatch,
        json.dumps(
            {
                "answer": "Ответ без опоры на фрагмент.",
                "refused": False,
                "used_source_ids": [],
            },
            ensure_ascii=False,
        ),
    )

    assert result["refused"] is True
    assert result["answer"] == RU_REFUSAL
    assert result["sources"] == []


def test_unknown_source_id_is_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _ask(
        monkeypatch,
        json.dumps(
            {
                "answer": "Ответ со ссылкой вне контекста.",
                "refused": False,
                "used_source_ids": ["S9"],
            },
            ensure_ascii=False,
        ),
    )

    assert result["refused"] is True
    assert result["answer"] == RU_REFUSAL
    assert result["sources"] == []


def test_answer_keeps_only_existing_s2(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _ask(
        monkeypatch,
        json.dumps(
            {
                "answer": "Ответ по второму фрагменту.",
                "refused": False,
                "used_source_ids": ["S2", "S9"],
            },
            ensure_ascii=False,
        ),
    )

    assert result["refused"] is False
    assert result["answer"] == "Ответ по второму фрагменту."
    assert result["used_source_ids"] == ["S2"]
    assert [item["document_id"] for item in result["sources"]] == ["D2"]
    assert result["sources"][0]["content"] == "второй фрагмент"
