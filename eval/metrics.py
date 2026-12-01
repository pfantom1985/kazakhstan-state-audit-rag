"""Метрики вводной 9. Сеть и модель не вызываются."""

from __future__ import annotations

from typing import Any


def document_recall_at_k(
    item: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
) -> float | None:
    """Для out_of_scope — null. Считаются doc_id извлечённых чанков, не sources модели."""
    if item.get("type") == "out_of_scope":
        return None

    expected = {
        str(source.get("doc_id") or "")
        for source in item.get("expected_sources") or []
        if source.get("doc_id")
    }
    retrieved = {
        str(chunk.get("doc_id") or chunk.get("document_id") or "")
        for chunk in retrieved_chunks
    }
    retrieved.discard("")
    if not expected:
        return None
    return len(expected & retrieved) / len(expected)


def citation_correctness(
    item: dict[str, Any],
    *,
    context_chunks: list[dict[str, Any]],
    cited_chunk_ids: list[str],
    refused: bool,
) -> bool:
    """Членство цитаты в поданном контексте. Пустой список для содержательного ответа — неуспех."""
    context_ids = {
        str(chunk.get("chunk_id") or "")
        for chunk in context_chunks
        if chunk.get("chunk_id")
    }
    if item.get("type") == "out_of_scope":
        return bool(refused) and not cited_chunk_ids

    if not cited_chunk_ids:
        return False
    return all(chunk_id in context_ids for chunk_id in cited_chunk_ids)


def refusal_fields(
    item: dict[str, Any],
    *,
    refused: bool,
    answer: str,
    refusal_phrases: set[str],
) -> dict[str, bool | None]:
    """refused=true само по себе успехом не считается: текст должен быть жёсткой фразой отказа."""
    hard_refusal = answer.strip() in refusal_phrases
    if item.get("type") == "out_of_scope":
        return {
            "refusal_correct": bool(refused and hard_refusal),
            "false_refusal": None,
        }
    return {
        "refusal_correct": None,
        "false_refusal": bool(refused),
    }
