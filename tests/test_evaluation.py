"""Метрики evaluation без OpenAI и без PDF."""

import json
from pathlib import Path
from typing import Any

import pytest

from rag.agent import _detect_question_language
from rag.evaluation import (
    _extract_keywords,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
    main as legacy_evaluation_main,
    run_evaluation,
)

QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
LEGACY_DATASET_PATH = Path(__file__).resolve().parents[1] / "evaluation_dataset.json"


def _load_questions() -> list[dict[str, Any]]:
    rows = []
    for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def test_kazakh_letters_stay_in_keywords() -> None:
    word = "қңғәөүұһі"
    keywords = _extract_keywords(f"Мақсаты: {word}.")

    assert word in keywords
    assert "мақсаты" in keywords
    assert _extract_keywords(word.upper()) == {word}


def test_legacy_dataset_languages_are_ru_kz_en() -> None:
    dataset = json.loads(LEGACY_DATASET_PATH.read_text(encoding="utf-8"))
    rows = dataset["in_scope"] + dataset["out_of_scope"]

    assert {row["language"] for row in rows} <= {"ru", "kz", "en"}
    kazakh = [row for row in rows if row["language"] == "kz"]
    assert len(kazakh) == 7
    for row in kazakh:
        assert _detect_question_language(row["question"]) == "kz"


def test_question_set_matches_assignment_contract() -> None:
    rows = _load_questions()

    assert len(rows) == 20
    assert len({row["id"] for row in rows}) == 20
    assert sum(row["type"] == "in_scope" for row in rows) == 15
    assert sum(row["type"] == "out_of_scope" for row in rows) == 5
    assert sum(row["split"] == "held_out" for row in rows) == 5
    assert sum(row["split"] == "dev" for row in rows) == 15
    for language in ("ru", "kz", "en"):
        assert sum(row["language"] == language for row in rows) >= 5

    for row in rows:
        assert _detect_question_language(row["question"]) == row["language"]
        assert row["expected_answer_points"]
        assert isinstance(row["expected_sources"], list)
        if row["type"] == "in_scope":
            assert row["expected_sources"]
            assert all(source["doc_id"] and source["article"] for source in row["expected_sources"])
        else:
            assert row["expected_sources"] == []


def test_legacy_cli_does_not_run_dataset() -> None:
    with pytest.raises(SystemExit) as caught:
        legacy_evaluation_main()

    assert "python -m eval.run" in str(caught.value)


def test_run_evaluation_calls_answer_once_per_item(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = {
        "in_scope": [
            {
                "question": "Что является целью?",
                "expected_answer_points": ["анализ и оценка"],
                "expected_sources": [{"document_id": "D1", "article": "3"}],
            },
            {
                "question": "Что проверяется в рамках аудита эффективности?",
                "expected_answer_points": ["отсутствует в ответе"],
                "expected_sources": [{"document_id": "D1", "article": "9"}],
            },
        ],
        "out_of_scope": [
            {
                "question": "Какой налог?",
                "expected_answer_points": ["налоговому праву"],
                "expected_sources": [],
            }
        ],
    }
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    calls: list[str] = []

    def fake_answer(
        question: str,
        strategy: str = "structure_aware",
        top_k: int | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        calls.append(question)
        return {
            "answer": "анализ и оценка вне области",
            "refused": False,
            "used_source_ids": ["S1"],
            "sources": [
                {
                    "document_id": "D1",
                    "article": "3",
                    "articles": "3",
                }
            ],
        }

    def fail_generation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("повторная генерация")

    monkeypatch.setattr("rag.evaluation.answer", fake_answer)
    monkeypatch.setattr("rag.evaluation.traced_answer", fail_generation)

    metrics = run_evaluation(
        dataset_path=str(path),
        strategy="structure_aware",
        top_k=3,
    )

    assert calls == [
        "Что является целью?",
        "Что проверяется в рамках аудита эффективности?",
        "Какой налог?",
    ]
    assert metrics["per_metric"]["context_recall"] == [1.0, 0.0, 1.0]
    assert metrics["per_metric"]["context_precision"] == [1.0, 0.0, 0.0]
    assert metrics["per_metric"]["answer_relevancy"] == [1.0, 0.0, 0.0]
    assert metrics["per_metric"]["faithfulness"] == [1.0, 0.5, 1.0]


def test_public_metrics_reuse_result_without_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_generation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("повторная генерация")

    monkeypatch.setattr("rag.evaluation.answer", fail_generation)
    monkeypatch.setattr("rag.evaluation.traced_answer", fail_generation)

    result = {
        "answer": "қңғәөүұһі және анализ",
        "refused": False,
        "used_source_ids": ["S1"],
        "sources": [
            {
                "document_id": "D1",
                "article": "3",
                "articles": "3",
            }
        ],
    }
    expected_sources = [{"document_id": "D1", "article": "3"}]

    assert context_recall("сұрақ", expected_sources, result=result) == 1.0
    assert context_precision("сұрақ", expected_sources, result=result) == 1.0
    assert answer_relevancy("сұрақ", ["қңғәөүұһі"], result=result) == 1.0
    assert faithfulness("сұрақ", expected_sources, result=result) == 1.0
