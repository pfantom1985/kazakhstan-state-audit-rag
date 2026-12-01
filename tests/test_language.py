"""Детектор языка. Сеть и модель не вызываются."""

import pytest

from rag.agent import _detect_question_language, _resolve_answer_language


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Что является целью государственного аудита?", "ru"),
        ("Какова цель государственного аудита?", "ru"),
        ("Мемлекеттік аудиттің мақсаты қандай?", "kz"),
        ("What is the purpose of state audit?", "en"),
        ("Memlekettik audittin maqsaty qandai?", "kz"),
        ("Memlekettik audit", "kz"),
        ("qazaq maqsaty", "kz"),
        ("What is цель аудита", "ru"),
        ("What is the purpose of state \u0430udit?", "en"),
        ("Audit \u049b", "kz"),
    ],
)
def test_detect_question_language(question: str, expected: str) -> None:
    assert _detect_question_language(question) == expected


def test_selector_overrides_detector() -> None:
    question = "What is the purpose of state audit?"

    assert _resolve_answer_language(question, "kz") == "kz"
    assert _resolve_answer_language(question, " RU ") == "ru"
    assert _resolve_answer_language(question, None) == "en"
    assert _resolve_answer_language(question, "kk") == "en"
