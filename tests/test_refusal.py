"""Фиксированные тексты отказа. Сеть и модель не вызываются."""

import pytest

from rag.agent import refusal_message


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        (
            "ru",
            "В предоставленных фрагментах документов недостаточно информации "
            "для точного ответа на этот вопрос.",
        ),
        (
            "kz",
            "Берілген құжаттар үзінділерінде бұл сұраққа нақты жауап беруге "
            "жеткілікті ақпарат жоқ.",
        ),
        (
            "en",
            "The provided document excerpts do not contain enough information "
            "to answer this question accurately.",
        ),
    ],
)
def test_refusal_message(language: str, expected: str) -> None:
    assert refusal_message(language) == expected
