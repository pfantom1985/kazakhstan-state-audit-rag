"""Язык ответа задаётся селектором, второй перевод ответа не вызывается."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from api.main import AnswerRequest
from rag.agent import (
    _TRANSLATION_CACHE_MAX,
    _store_translation,
    _translate_to_russian,
    _translation_cache,
    answer,
    build_rag_messages,
    load_glossary,
    refusal_message,
)

ROOT = Path(__file__).resolve().parents[1]
GOAL_RU = "Что является целью государственного аудита?"
GOAL_KK = "Мемлекеттік аудиттің мақсаты қандай?"
GOAL_EN = "What is the purpose of state audit?"
GOAL_LATIN = "Memlekettik audittin maqsaty qandai?"


def test_prompt_and_glossary_use_kz() -> None:
    system = (ROOT / "prompts" / "system.md").read_text(encoding="utf-8")
    glossary = load_glossary()

    assert '"language": "ru | kz | en"' in system
    assert "секцией Sources" in system
    assert "Не добавляй список источников внутрь `answer`" not in system
    assert "kk" not in system.lower()
    assert "| ru | kz | en |" in glossary
    assert "Что является целью государственного аудита?" in glossary
    assert "Мемлекеттік аудиттің мақсаты не?" in glossary
    assert "What is the purpose of state audit?" in glossary
    assert "memleket" in glossary.lower()


def test_generation_message_keeps_original_question_and_russian_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    messages = build_rag_messages(
        GOAL_LATIN,
        "Русский фрагмент о цели аудита.",
        language="kz",
    )

    assert messages[1]["content"].count("Русский фрагмент о цели аудита.") == 1
    question_message = messages[2]["content"]
    assert GOAL_LATIN in question_message
    assert "(kz)" in question_message
    assert "мемлекеттік аудит" in question_message.lower()
    assert "retrieved_context" not in question_message or "русском" in question_message


def test_ui_sends_kz() -> None:
    source = (ROOT / "ui" / "app.py").read_text(encoding="utf-8")

    assert '"KZ": "kz"' in source
    assert '"language": _UI_TO_ANSWER_LANGUAGE[language]' in source


def test_api_accepts_only_ru_kz_en() -> None:
    assert AnswerRequest(question="x", language="kz").language == "kz"
    assert AnswerRequest(question="x").language is None

    with pytest.raises(ValidationError):
        AnswerRequest(question="x", language="kk")


def test_model_language_is_used_and_answer_is_not_retranslated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    retrieved: dict[str, Any] = {}

    def fail_second_translation(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("answer() не должен переводить ответ повторно")

    class _Completions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if kwargs.get("response_format"):
                content = json.dumps(
                    {
                        "language": "en",
                        "answer": "Мемлекеттік аудиттің мақсаты — тиімділік.",
                        "refused": False,
                        "used_source_ids": ["S1"],
                    },
                    ensure_ascii=False,
                )
            else:
                content = "Что является целью государственного аудита?"
            message = type("Message", (), {"content": content})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice], "usage": None})()

    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    monkeypatch.setattr("rag.agent._translate_from_russian", fail_second_translation)
    monkeypatch.setattr(
        "rag.agent.retrieve_chunks",
        lambda **kwargs: retrieved.update(kwargs) or (
            [
                {
                    "text": "Русская норма о цели аудита.",
                    "document_id": "D1",
                    "source": "D1",
                    "section_type": "article",
                    "section_title": "Статья 3",
                    "part": "",
                    "chapter": "",
                    "article": "3",
                    "articles": "3",
                    "distance": 0.1,
                }
            ],
            ["doc=D1"],
        ),
    )
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type("Client", (), {"chat": type("Chat", (), {"completions": _Completions()})()})(),
    )

    result = answer(GOAL_LATIN, language="kz", top_k=3)

    assert result["language"] == "en"
    assert result["refused"] is False
    assert result["answer"] == "Мемлекеттік аудиттің мақсаты — тиімділік."
    assert retrieved["question"] == "Что является целью государственного аудита?"
    assert retrieved["normalize_query"] is False
    assert len(calls) == 2
    generation = calls[1]["messages"][2]["content"]
    assert GOAL_LATIN in generation
    assert "(kz)" in generation
    assert "Русская норма о цели аудита." in calls[1]["messages"][1]["content"]
    assert "глоссарий" in calls[0]["messages"][0]["content"].lower()


def test_empty_target_answer_is_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps(
        {
            "language": "kz",
            "answer": "   ",
            "refused": False,
            "used_source_ids": ["S1"],
        },
        ensure_ascii=False,
    )

    class _Completions:
        def create(self, **kwargs: Any) -> Any:
            message = type("Message", (), {"content": payload})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice], "usage": None})()

    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    monkeypatch.setattr(
        "rag.agent.retrieve_chunks",
        lambda **kwargs: (
            [
                {
                    "text": "норма",
                    "document_id": "D1",
                    "source": "D1",
                    "section_type": "article",
                    "section_title": "Статья 3",
                    "part": "",
                    "chapter": "",
                    "article": "3",
                    "articles": "3",
                    "distance": 0.1,
                }
            ],
            ["doc=D1"],
        ),
    )
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type("Client", (), {"chat": type("Chat", (), {"completions": _Completions()})()})(),
    )

    result = answer(GOAL_RU, language="en", top_k=3)

    assert result["language"] == "en"
    assert result["refused"] is True
    assert result["answer"] == refusal_message("en")
    assert result["language"] != "kz"
    assert result["answer"] != ""
    assert result["sources"] == []


def test_empty_translation_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    class _Completions:
        def create(self, **kwargs: Any) -> Any:
            calls["n"] += 1
            content = "" if calls["n"] == 1 else "Цель аудита"
            message = type("Message", (), {"content": content})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice]})()

    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type("Client", (), {"chat": type("Chat", (), {"completions": _Completions()})()})(),
    )
    key = (GOAL_EN, "to_ru_en")
    _translation_cache.pop(key, None)
    try:
        assert _translate_to_russian(GOAL_EN, "en") == GOAL_EN
        assert key not in _translation_cache
        assert _translate_to_russian(GOAL_EN, "en") == "Цель аудита"
        assert calls["n"] == 2
        assert _translation_cache[key] == "Цель аудита"
    finally:
        _translation_cache.pop(key, None)


def test_translation_cache_lru_skips_empty() -> None:
    saved = list(_translation_cache.items())
    _translation_cache.clear()
    try:
        _store_translation(("blank", "to_ru_en"), "  ")
        assert ("blank", "to_ru_en") not in _translation_cache
        for index in range(_TRANSLATION_CACHE_MAX + 1):
            _store_translation((f"q{index}", "to_ru_en"), f"t{index}")
        assert ("q0", "to_ru_en") not in _translation_cache
        assert (f"q{_TRANSLATION_CACHE_MAX}", "to_ru_en") in _translation_cache
        assert len(_translation_cache) == _TRANSLATION_CACHE_MAX
    finally:
        _translation_cache.clear()
        _translation_cache.update(saved)


def test_goal_phrases_are_distinct_languages() -> None:
    from rag.agent import _detect_question_language

    assert _detect_question_language(GOAL_RU) == "ru"
    assert _detect_question_language(GOAL_KK) == "kz"
    assert _detect_question_language(GOAL_EN) == "en"
    assert _detect_question_language(GOAL_LATIN) == "kz"
