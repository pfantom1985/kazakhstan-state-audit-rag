"""RAG_TOP_K, RAG_CANDIDATE_K и RAG_MAX_DISTANCE. Индекс не нужен."""

from typing import Any

import pytest
from pydantic import ValidationError

from api.main import AnswerRequest, create_answer
from rag.agent import (
    CANDIDATE_K,
    TOP_K,
    answer,
    parse_retrieval_settings,
    retrieve_chunks,
)


def test_defaults_when_env_empty() -> None:
    settings = parse_retrieval_settings("", "", "")

    assert settings.top_k == 3
    assert settings.candidate_k == 10
    assert settings.max_distance is None


def test_candidate_k_below_top_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="RAG_CANDIDATE_K"):
        parse_retrieval_settings("8", "4", "")


def test_top_k_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="RAG_TOP_K"):
        parse_retrieval_settings("11", "12", "")


def test_distance_empty_is_disabled_and_number_is_kept() -> None:
    assert parse_retrieval_settings("5", "10", "").max_distance is None
    assert parse_retrieval_settings("5", "10", "0.4").max_distance == 0.4

    with pytest.raises(ValueError, match="RAG_MAX_DISTANCE"):
        parse_retrieval_settings("5", "10", "нет")


def test_loaded_defaults_match_env_example() -> None:
    assert 1 <= TOP_K <= 10
    assert CANDIDATE_K >= TOP_K


class _Collection:
    def __init__(self) -> None:
        self.n_results: int | None = None

    def count(self) -> int:
        return 3

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
    ) -> dict[str, Any]:
        self.n_results = n_results
        docs = ["близкий", "средний", "дальний"][:n_results]
        metas = [
            {"document_id": "D1", "chunk_index": index}
            for index in range(n_results)
        ]
        distances = [0.1, 0.5, 0.9][:n_results]
        return {
            "documents": [docs],
            "metadatas": [metas],
            "distances": [distances],
        }


def _patch_retrieval(monkeypatch: pytest.MonkeyPatch) -> _Collection:
    collection = _Collection()
    monkeypatch.setattr("rag.agent.RAG_HYBRID_ENABLED", False)
    monkeypatch.setattr("rag.agent.load_embedding_model", lambda: object())
    monkeypatch.setattr("rag.agent.embed_query", lambda model, text: [0.0])
    monkeypatch.setattr(
        "rag.agent.load_chroma_collection",
        lambda strategy: collection,
    )
    return collection


def test_max_distance_drops_far_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_retrieval(monkeypatch)
    monkeypatch.setattr("rag.agent.MAX_DISTANCE", 0.4)

    chunks, _summary = retrieve_chunks(
        "Какие документы принимаются?",
        top_k=3,
        candidate_k=10,
        normalize_query=False,
    )

    assert [chunk["distance"] for chunk in chunks] == [0.1]


def test_top_k_limits_without_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    collection = _patch_retrieval(monkeypatch)
    monkeypatch.setattr("rag.agent.MAX_DISTANCE", None)

    chunks, _summary = retrieve_chunks(
        "Какие документы принимаются?",
        top_k=2,
        candidate_k=10,
        normalize_query=False,
    )

    assert collection.n_results == 3
    assert [chunk["text"] for chunk in chunks] == ["близкий", "средний"]


def test_answer_uses_configured_window(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_retrieve(**kwargs: Any) -> tuple[list[Any], list[str]]:
        seen.update(kwargs)
        return [], []

    monkeypatch.setattr("rag.agent.TOP_K", 5)
    monkeypatch.setattr("rag.agent.CANDIDATE_K", 10)
    monkeypatch.setattr("rag.agent.retrieve_chunks", fake_retrieve)
    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type(
            "Client",
            (),
            {
                "chat": type(
                    "Chat",
                    (),
                    {
                        "completions": type(
                            "Completions",
                            (),
                            {
                                "create": staticmethod(
                                    lambda **kwargs: type(
                                        "Response",
                                        (),
                                        {
                                            "choices": [
                                                type(
                                                    "Choice",
                                                    (),
                                                    {
                                                        "message": type(
                                                            "Message",
                                                            (),
                                                            {
                                                                "content": (
                                                                    '{"answer":"x",'
                                                                    '"refused":true,'
                                                                    '"used_source_ids":[]}'
                                                                )
                                                            },
                                                        )()
                                                    },
                                                )()
                                            ],
                                            "usage": None,
                                        },
                                    )()
                                )
                            },
                        )()
                    },
                )()
            },
        )(),
    )

    answer("Какие документы принимаются по результатам?")

    assert seen["top_k"] == 5
    assert seen["candidate_k"] == 10


def test_request_top_k_range_and_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        AnswerRequest(question="Какие документы принимаются?", top_k=11)

    seen: dict[str, Any] = {}

    def fake_answer(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {
            "answer": "ok",
            "sources": [],
            "trace_id": None,
            "refused": True,
            "language": "ru",
        }

    monkeypatch.setattr("api.main.rag_answer", fake_answer)

    omitted = AnswerRequest(question="Какие документы принимаются?")
    create_answer(omitted)
    assert seen["top_k"] is None

    create_answer(AnswerRequest(question="Какие документы принимаются?", top_k=4))
    assert seen["top_k"] == 4
