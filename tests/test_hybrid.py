"""BM25 + RRF. Индекс, OpenAI и PDF не нужны."""

from typing import Any

import pytest

from rag.agent import _build_context_with_budget, retrieve_chunks
from rag.hybrid import bm25_scores, hybrid_enabled, rrf_fuse, tokenize


def test_hybrid_flag_is_only_one() -> None:
    assert hybrid_enabled("1") is True
    assert hybrid_enabled(" 1 ") is True
    assert hybrid_enabled("") is False
    assert hybrid_enabled("0") is False
    assert hybrid_enabled("true") is False


def test_kazakh_letters_stay_in_bm25_tokens() -> None:
    assert tokenize("Қаржылық есеп") == ["қаржылық", "есеп"]


def test_bm25_prefers_literal_financial_audit() -> None:
    documents = [
        "аудит эффективности проверяет экономность и результативность",
        "аудит финансовой отчетности оценивает достоверность учета",
    ]
    scores = bm25_scores(
        "Что оценивается при аудите финансовой отчетности?",
        documents,
    )

    assert scores[1] > scores[0]
    assert scores[0] == 0.0


def test_rrf_promotes_item_present_in_both_lists() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["c"]])

    assert fused[0] == "c"
    assert fused[1:] == ["a", "b"]


HITS = [
    (
        "a",
        "близкий вектор без нужных слов",
        {"document_id": "D1", "chunk_index": 0},
        0.1,
    ),
    (
        "b",
        "средний вектор без нужных слов",
        {"document_id": "D2", "chunk_index": 1},
        0.2,
    ),
    (
        "c",
        "аудит финансовой отчетности оценивает достоверность учета",
        {"document_id": "D3", "chunk_index": 2},
        0.9,
    ),
]


class _Collection:
    def __init__(self) -> None:
        self.get_calls = 0

    def count(self) -> int:
        return len(HITS)

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
    ) -> dict[str, Any]:
        rows = HITS[:n_results]
        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1] for row in rows]],
            "metadatas": [[row[2] for row in rows]],
            "distances": [[row[3] for row in rows]],
        }

    def get(self, *, include: list[str]) -> dict[str, Any]:
        self.get_calls += 1
        return {
            "ids": [row[0] for row in HITS],
            "documents": [row[1] for row in HITS],
            "metadatas": [row[2] for row in HITS],
        }


def _patch(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> _Collection:
    collection = _Collection()
    monkeypatch.setattr("rag.agent.RAG_HYBRID_ENABLED", enabled)
    monkeypatch.setattr("rag.agent.MAX_DISTANCE", None)
    monkeypatch.setattr("rag.agent.load_embedding_model", lambda: object())
    monkeypatch.setattr("rag.agent.embed_query", lambda model, text: [0.0])
    monkeypatch.setattr(
        "rag.agent.load_chroma_collection",
        lambda strategy: collection,
    )
    return collection


def test_hybrid_off_does_not_read_corpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection = _patch(monkeypatch, False)

    chunks, _summary = retrieve_chunks(
        "Что оценивается при аудите финансовой отчетности?",
        top_k=2,
        candidate_k=10,
        normalize_query=False,
    )

    assert collection.get_calls == 0
    assert [chunk["text"] for chunk in chunks] == [HITS[0][1], HITS[1][1]]
    assert "retrieval_order" not in chunks[0]


def test_hybrid_on_promotes_lexical_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection = _patch(monkeypatch, True)

    chunks, _summary = retrieve_chunks(
        "Что оценивается при аудите финансовой отчетности?",
        top_k=2,
        candidate_k=10,
        normalize_query=False,
    )

    assert collection.get_calls == 1
    assert chunks[0]["document_id"] == "D3"
    assert chunks[0]["retrieval_order"] == 0
    assert chunks[0]["distance"] == 0.9
    assert [chunk["retrieval_order"] for chunk in chunks] == [0, 1]


def test_hybrid_keeps_lexical_hit_past_distance_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, True)
    monkeypatch.setattr("rag.agent.MAX_DISTANCE", 0.4)

    chunks, _summary = retrieve_chunks(
        "Что оценивается при аудите финансовой отчетности?",
        top_k=2,
        candidate_k=10,
        normalize_query=False,
    )

    assert "D3" in [chunk["document_id"] for chunk in chunks]


def test_hybrid_context_keeps_rrf_order() -> None:
    chunks = [
        {
            "text": "лексический",
            "distance": 0.9,
            "retrieval_order": 0,
        },
        {
            "text": "векторный",
            "distance": 0.1,
            "retrieval_order": 1,
        },
    ]

    context, indices = _build_context_with_budget(chunks)

    assert indices == [0, 1]
    assert context.index("лексический") < context.index("векторный")
