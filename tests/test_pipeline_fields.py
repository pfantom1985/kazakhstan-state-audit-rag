"""Поля result/trace заполняет runtime, не JSON модели."""

import json
from typing import Any

import pytest

from rag.agent import answer, last_pipeline_trace


def test_runtime_splits_chunks_and_ignores_model_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved = [
        {
            "text": "один",
            "chunk_id": "A",
            "document_id": "D1",
            "article": "1",
            "distance": 0.1,
        },
        {
            "text": "x" * 100,
            "chunk_id": "B",
            "document_id": "D1",
            "article": "2",
            "distance": 0.2,
        },
    ]

    class _Completions:
        def create(self, **kwargs: Any) -> Any:
            content = json.dumps(
                {
                    "language": "ru",
                    "answer": "Ответ по первому фрагменту.",
                    "refused": False,
                    "used_source_ids": ["S1"],
                    "cited_chunk_ids": ["FAKE"],
                    "retrieved_chunks": [{"chunk_id": "FAKE"}],
                },
                ensure_ascii=False,
            )
            message = type("Message", (), {"content": content})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice], "usage": None})()

    monkeypatch.setattr("rag.agent.MAX_CONTEXT_TOKENS", 20)
    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    monkeypatch.setattr(
        "rag.agent.retrieve_chunks",
        lambda **kwargs: (retrieved, ["doc=D1"]),
    )
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type(
            "Client",
            (),
            {"chat": type("Chat", (), {"completions": _Completions()})()},
        )(),
    )

    result = answer("Что проверяется?", top_k=3)

    assert result["answer"] == "Ответ по первому фрагменту."
    assert [chunk["chunk_id"] for chunk in result["retrieved_chunks"]] == ["A", "B"]
    assert [chunk["chunk_id"] for chunk in result["context_chunks"]] == ["A"]
    assert result["cited_chunk_ids"] == ["A"]

    trace = last_pipeline_trace()
    context = trace["messages"][1]["content"]
    assert "doc_id=D1" in context
    assert "article=1" in context
    assert "article=2" not in context
    assert trace["answer"] == result["answer"]
    assert trace["retrieved_chunks"] == result["retrieved_chunks"]
    assert trace["context_chunks"] == result["context_chunks"]
    assert trace["cited_chunk_ids"] == ["A"]
    assert trace["top_k"] == 3


def test_trace_uses_loaded_prompt_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rag.prompts.load_system_prompt",
        lambda: ("SYSTEM TEXT", "system@v4"),
    )
    monkeypatch.setattr(
        "rag.prompts.load_judge_prompt",
        lambda: ("JUDGE TEXT", "judge@v2"),
    )

    class _Completions:
        def create(self, **kwargs: Any) -> Any:
            content = json.dumps(
                {
                    "language": "ru",
                    "answer": "Короткий ответ.",
                    "refused": False,
                    "used_source_ids": ["S1"],
                },
                ensure_ascii=False,
            )
            message = type("Message", (), {"content": content})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice], "usage": None})()

    monkeypatch.setattr(
        "rag.agent.retrieve_chunks",
        lambda **kwargs: (
            [
                {
                    "text": "норма",
                    "chunk_id": "A",
                    "document_id": "D1",
                    "article": "1",
                    "distance": 0.1,
                }
            ],
            ["doc=D1"],
        ),
    )
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: type(
            "Client",
            (),
            {"chat": type("Chat", (), {"completions": _Completions()})()},
        )(),
    )

    answer("Что проверяется?")

    trace = last_pipeline_trace()
    assert trace["system_prompt_version"] == "system@v4"
    assert trace["judge_prompt_version"] == "judge@v2"
    rendered = "\n".join(message["content"] for message in trace["messages"])
    assert "SYSTEM TEXT" in rendered
    assert "JUDGE TEXT" not in rendered
