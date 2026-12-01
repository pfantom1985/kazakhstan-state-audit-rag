"""Ключ обязателен, в лог не попадает текст вопроса, trace_id — 32 hex."""

import logging
from typing import Any

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from api.main import AnswerRequest, FeedbackRequest, create_answer, health_check
from rag.agent import _translate_from_russian, _translate_to_russian, _translation_cache


def test_health_stays_open() -> None:
    assert health_check() == {"status": "ok"}


def test_answer_log_has_length_not_text(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    question = "SecretQuestionTextZz"
    monkeypatch.setattr(
        "api.main.rag_answer",
        lambda **kwargs: {
            "answer": "ok",
            "sources": [],
            "trace_id": None,
            "refused": False,
            "language": "ru",
        },
    )

    with caplog.at_level(logging.INFO, logger="rag_app"):
        create_answer(
            AnswerRequest(question=question, strategy="fixed_size"),
        )

    assert question not in caplog.text
    assert f"question_len={len(question)}" in caplog.text
    assert "strategy=fixed_size" in caplog.text


def test_missing_file_detail_hides_path(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_path = "/secret/corpus/D1.pdf"

    def raise_missing(**kwargs: Any) -> None:
        raise FileNotFoundError(secret_path)

    monkeypatch.setattr("api.main.rag_answer", raise_missing)

    with caplog.at_level(logging.ERROR, logger="rag_app"):
        with pytest.raises(HTTPException) as exc_info:
            create_answer(AnswerRequest(question="Какие документы принимаются?"))

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Не найден обязательный файл"
    assert secret_path not in exc_info.value.detail
    assert secret_path in caplog.text


def test_feedback_trace_id_is_32_hex() -> None:
    FeedbackRequest(trace_id="a" * 32, score=1)
    FeedbackRequest(trace_id="AB" * 16, score=0)

    with pytest.raises(ValidationError):
        FeedbackRequest(trace_id="not-a-trace", score=1)

    with pytest.raises(ValidationError):
        FeedbackRequest(trace_id="a" * 31, score=1)


def test_translation_log_has_lengths_only(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    question = "KazakhSecretQuestionZz"
    translated = "RussianSecretAnswerZz"
    answer_ru = "SourceSecretAnswerZz"
    answer_en = "EnglishSecretAnswerZz"

    class _Completions:
        def __init__(self, content: str) -> None:
            self._content = content

        def create(self, **kwargs: Any) -> Any:
            message = type("Message", (), {"content": self._content})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice]})()

    contents = iter((translated, answer_en))
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type(
            "Client",
            (),
            {
                "chat": type(
                    "Chat",
                    (),
                    {"completions": _Completions(next(contents))},
                )()
            },
        )(),
    )

    try:
        with caplog.at_level(logging.INFO, logger="rag.agent"):
            assert _translate_to_russian(question, "en") == translated
            assert _translate_to_russian(question, "en") == translated
            assert _translate_from_russian(answer_ru, "en") == answer_en
    finally:
        _translation_cache.pop((question, "to_ru_en"), None)
        _translation_cache.pop((answer_ru, "from_ru_en"), None)

    for secret in (question, translated, answer_ru, answer_en):
        assert secret not in caplog.text
    assert "question_len=" in caplog.text
    assert "translation_len=" in caplog.text
    assert "lang=en" in caplog.text
