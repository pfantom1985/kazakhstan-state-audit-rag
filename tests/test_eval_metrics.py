"""Метрики eval/run без OpenAI."""

import json
from pathlib import Path

from eval.metrics import (
    citation_correctness,
    document_recall_at_k,
    refusal_fields,
)
from eval.run import choose_strategy, replaces_report, score_item, write_results
from rag.agent import refusal_message


def test_document_recall_uses_retrieved_ids_not_model_sources() -> None:
    item = {
        "type": "in_scope",
        "expected_sources": [{"doc_id": "D1", "article": "3"}],
    }
    retrieved = [{"doc_id": "D1", "chunk_id": "A"}, {"doc_id": "D2", "chunk_id": "B"}]

    assert document_recall_at_k(item, retrieved) == 1.0
    assert document_recall_at_k({**item, "type": "out_of_scope"}, retrieved) is None


def test_empty_citation_is_not_success_for_substantive_answer() -> None:
    item = {"type": "in_scope"}

    assert (
        citation_correctness(
            item,
            context_chunks=[{"chunk_id": "A"}],
            cited_chunk_ids=[],
            refused=False,
        )
        is False
    )
    assert (
        citation_correctness(
            item,
            context_chunks=[{"chunk_id": "A"}],
            cited_chunk_ids=["A"],
            refused=False,
        )
        is True
    )
    assert (
        citation_correctness(
            item,
            context_chunks=[{"chunk_id": "A"}],
            cited_chunk_ids=["Z"],
            refused=False,
        )
        is False
    )


def test_refusal_flag_alone_is_not_enough() -> None:
    phrases = {refusal_message("ru"), refusal_message("kz"), refusal_message("en")}
    out_of_scope = {"type": "out_of_scope"}

    assert refusal_fields(
        out_of_scope,
        refused=True,
        answer="Выдуманный содержательный ответ.",
        refusal_phrases=phrases,
    )["refusal_correct"] is False
    assert refusal_fields(
        out_of_scope,
        refused=True,
        answer=refusal_message("kz"),
        refusal_phrases=phrases,
    )["refusal_correct"] is True
    assert refusal_fields(
        {"type": "in_scope"},
        refused=True,
        answer=refusal_message("ru"),
        refusal_phrases=phrases,
    )["false_refusal"] is True


def test_score_item_records_judge_error_separately(monkeypatch) -> None:
    def fail_judge(**kwargs):
        raise RuntimeError("api down")

    monkeypatch.setattr("eval.run.judge_answer", fail_judge)
    item = {
        "id": "Q16",
        "split": "dev",
        "type": "out_of_scope",
        "language": "ru",
        "question": "Какой налог на прибыль у ИП в 2026 году?",
        "expected_answer_points": ["нет в корпусе"],
        "expected_sources": [],
    }
    result = {
        "answer": refusal_message("ru"),
        "refused": True,
        "language": "ru",
        "retrieved_chunks": [],
        "context_chunks": [],
        "cited_chunk_ids": [],
    }

    row = score_item(item, result)

    assert row["answer_correctness"] is None
    assert row["citation_support"] is None
    assert row["language_match_method"] == "detector"
    assert row["evaluation_error"] == "RuntimeError: api down"
    assert row["refusal_correct"] is True


def test_strategy_choice_ignores_held_out() -> None:
    rows = [
        {
            "split": "dev",
            "strategy": "structure_aware",
            "type": "in_scope",
            "document_recall_at_k": 0.0,
            "answer_correctness": 0,
            "citation_correctness": False,
            "language_match": True,
            "refusal_correct": None,
            "false_refusal": False,
            "evaluation_error": None,
        },
        {
            "split": "dev",
            "strategy": "fixed_size",
            "type": "in_scope",
            "document_recall_at_k": 1.0,
            "answer_correctness": 2,
            "citation_correctness": True,
            "language_match": True,
            "refusal_correct": None,
            "false_refusal": False,
            "evaluation_error": None,
        },
        {
            "split": "held_out",
            "strategy": "structure_aware",
            "type": "in_scope",
            "document_recall_at_k": 1.0,
            "answer_correctness": 2,
            "citation_correctness": True,
            "language_match": True,
            "refusal_correct": None,
            "false_refusal": False,
            "evaluation_error": None,
        },
    ]

    assert choose_strategy(rows) == "fixed_size"


def test_saved_run_has_manual_citation_support() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "eval_20261130T102031Z.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["rows"]

    assert payload["citation_support_review"]["method"] == "manual"
    assert all(isinstance(row["citation_support"], bool) for row in rows)
    unsupported = {
        (row["id"], row["strategy"])
        for row in rows
        if row["citation_support"] is False
    }
    assert unsupported == {("Q02", "fixed_size"), ("Q12", "fixed_size")}
    q07 = next(
        row
        for row in rows
        if row["id"] == "Q07" and row["strategy"] == "fixed_size"
    )
    assert q07["citation_support"] is True


def test_saved_run_has_manual_judge_score_review() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "eval_20261130T102031Z.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    review = payload["judge_score_review"]
    checks = review["checks"]
    by_key = {(item["id"], item["strategy"]): item for item in checks}

    assert review["method"] == "manual"
    assert review["scores_unchanged"] is True
    assert review["checked"] == len(checks) >= 5
    assert by_key[("Q01", "structure_aware")]["manual"] == 2
    assert by_key[("Q19", "structure_aware")] == {
        "id": "Q19",
        "strategy": "structure_aware",
        "judge": 0,
        "manual": 2,
        "agree": False,
        "note": by_key[("Q19", "structure_aware")]["note"],
    }
    assert by_key[("Q02", "fixed_size")]["manual"] == 2
    assert by_key[("Q07", "fixed_size")]["manual"] == 0
    assert by_key[("Q12", "fixed_size")]["manual"] == 2
    assert by_key[("Q09", "structure_aware")]["manual"] == 1
    stored = {
        (row["id"], row["strategy"]): row["answer_correctness"] for row in payload["rows"]
    }
    for item in checks:
        assert stored[(item["id"], item["strategy"])] == item["judge"]
        assert item["agree"] is (item["judge"] == item["manual"])


def test_current_index_run_is_manually_reviewed() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "eval_20261201T121059Z.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["rows"]
    kazakh_letters = set("қңғәөүұһі")

    assert payload["chosen_strategy"] == "structure_aware"
    assert payload["citation_support_review"]["method"] == "manual"
    assert payload["observed_language_review"]["mismatches"] == []
    assert payload["judge_score_review"]["scores_unchanged"] is True
    unsupported = {
        (row["id"], row["strategy"])
        for row in rows
        if row["citation_support"] is False
    }
    assert unsupported == {("Q02", "fixed_size"), ("Q12", "fixed_size")}
    for row in rows:
        body = row["answer"].split("\nSources", 1)[0]
        assert row["language_match_method"] == "manual"
        assert row["observed_language"] == row["language"]
        letters = set(body.lower())
        if row["language"] == "kz":
            assert letters & kazakh_letters
        elif row["language"] == "ru":
            assert not (letters & kazakh_letters)
    q07 = next(
        row for row in rows if row["id"] == "Q07" and row["strategy"] == "structure_aware"
    )
    q09 = next(
        row for row in rows if row["id"] == "Q09" and row["strategy"] == "structure_aware"
    )
    assert "үнемділік" in q07["answer"]
    assert "шынайылық" in q09["answer"]
    assert "экономикалық" not in q07["answer"]
    assert "дәйектілік" not in q09["answer"]
    review = payload["kazakh_review"]
    assert review["proficient_reviewer"] is False
    assert payload["observed_language_review"]["proficient_reviewer"] is False
    assert review["questions"] == ["Q06", "Q07", "Q08", "Q09", "Q10", "Q18", "Q19"]


def test_saved_run_language_was_read_manually() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "eval_20261130T102031Z.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    kazakh_letters = set("қңғәөүұһі")

    assert payload["observed_language_review"]["method"] == "manual"
    assert payload["observed_language_review"]["mismatches"] == []
    for row in payload["rows"]:
        body = row["answer"].split("\nSources", 1)[0]
        assert row["language_match_method"] == "manual"
        assert row["observed_language"] == row["language"]
        assert row["language_match"] is True
        letters = set(body.lower())
        if row["language"] == "kz":
            assert letters & kazakh_letters
        elif row["language"] == "en":
            assert any("a" <= char <= "z" for char in body.lower())
            assert not (letters & kazakh_letters)
        else:
            assert any("а" <= char <= "я" or char == "ё" for char in body.lower())
            assert not (letters & kazakh_letters)


def _eval_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "Q01",
        "split": "dev",
        "strategy": "structure_aware",
        "type": "in_scope",
        "document_recall_at_k": 1.0,
        "answer_correctness": 2,
        "citation_correctness": True,
        "citation_support": None,
        "language_match": True,
        "language_match_method": "detector",
        "refusal_correct": None,
        "false_refusal": False,
        "evaluation_error": None,
    }
    row.update(overrides)
    return row


def test_unreviewed_run_keeps_existing_report(monkeypatch, tmp_path: Path) -> None:
    results = tmp_path / "results"
    report = tmp_path / "REPORT.md"
    results.mkdir()
    report.write_text("reviewed\n", encoding="utf-8")
    monkeypatch.setattr("eval.run.RESULTS_DIR", results)
    monkeypatch.setattr("eval.run.REPORT_PATH", report)
    rows = [
        _eval_row(strategy="structure_aware"),
        _eval_row(id="Q02", strategy="fixed_size"),
    ]

    assert replaces_report(rows) is False
    write_results(rows)

    assert report.read_text(encoding="utf-8") == "reviewed\n"
    assert list(results.glob("eval_*.json"))
    assert list(results.glob("eval_*.md"))


def test_missing_report_is_created(monkeypatch, tmp_path: Path) -> None:
    results = tmp_path / "results"
    report = tmp_path / "REPORT.md"
    results.mkdir()
    monkeypatch.setattr("eval.run.RESULTS_DIR", results)
    monkeypatch.setattr("eval.run.REPORT_PATH", report)
    rows = [
        _eval_row(strategy="structure_aware"),
        _eval_row(id="Q02", strategy="fixed_size"),
    ]

    assert replaces_report(rows) is True
    write_results(rows)

    assert "Выбранная стратегия" in report.read_text(encoding="utf-8")


def test_reviewed_run_replaces_report(monkeypatch, tmp_path: Path) -> None:
    results = tmp_path / "results"
    report = tmp_path / "REPORT.md"
    results.mkdir()
    report.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr("eval.run.RESULTS_DIR", results)
    monkeypatch.setattr("eval.run.REPORT_PATH", report)
    rows = [
        _eval_row(
            strategy="structure_aware",
            citation_support=True,
            language_match_method="manual",
        ),
        _eval_row(
            id="Q02",
            strategy="fixed_size",
            citation_support=False,
            language_match_method="manual",
        ),
    ]

    assert replaces_report(rows) is True
    write_results(rows)

    text = report.read_text(encoding="utf-8")
    assert text != "old\n"
    assert "Q02/fixed_size" in text
