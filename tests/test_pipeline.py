"""Один пайплайн answer() для режима с Langfuse и без него."""

import logging
from typing import Any, Self

import pytest

from rag import agent
from rag.langfuse import traced_answer

Q01 = "Какова цель государственного аудита?"
PIPELINE_LOG = "RAG pipeline: answer strategy=structure_aware top_k=3 language=ru"


class _Observation:
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def update(self, **kwargs: Any) -> None:
        return None


class _Langfuse:
    def __init__(self) -> None:
        self.names: list[str] = []

    def start_as_current_observation(self, name: str, **kwargs: Any) -> _Observation:
        self.names.append(name)
        return _Observation()


class _Usage:
    prompt_tokens = 3
    completion_tokens = 2
    total_tokens = 5


class _Message:
    content = (
        '{"language":"ru","answer":"Ответ из нормы.",'
        '"refused":false,"used_source_ids":["S1"]}'
    )


class _Choice:
    message = _Message()


class _Response:
    def __init__(self) -> None:
        self.choices = [_Choice()]
        self.usage = _Usage()


class _Completions:
    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self._calls = calls

    def create(self, **kwargs: Any) -> _Response:
        self._calls.append(kwargs)
        return _Response()


class _Chat:
    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.completions = _Completions(calls)


class _Client:
    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.chat = _Chat(calls)


def _chunk(document_id: str, text: str, distance: float = 0.2) -> dict[str, Any]:
    return {
        "text": text,
        "document_id": document_id,
        "source": document_id,
        "section_type": "article",
        "section_title": "Статья 1",
        "part": "",
        "chapter": "",
        "article": "1",
        "articles": "1",
        "distance": distance,
    }


def _install_generation_fakes(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("rag.agent.load_system_prompt", lambda: "system")
    monkeypatch.setattr(
        "rag.agent.retrieve_chunks",
        lambda **kwargs: (chunks, ["doc=D1"]),
    )
    monkeypatch.setattr(
        "rag.agent.load_openai_client",
        lambda: _Client(calls),
    )
    return calls


def test_query_expansion_removed() -> None:
    assert not hasattr(agent, "QUERY_EXPANSIONS")
    assert not hasattr(agent, "_query_expansion")


def test_equal_distance_keeps_retrieval_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = _chunk("D2", "прочий фрагмент")
    boosted = _chunk(
        "D1",
        "внешний государственный аудит, задачами которого являются контроль",
    )
    _install_generation_fakes(monkeypatch, [other, boosted])

    agent.answer("Какие документы принимаются по результатам?", top_k=3)

    context = agent.last_pipeline_trace()["messages"][1]["content"]
    first_source, second_source = context.split("</source>", maxsplit=1)
    assert "прочий фрагмент" in first_source
    assert "внешний государственный аудит" in second_source


@pytest.mark.parametrize("langfuse_enabled", [False, True])
def test_q01_uses_single_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    langfuse_enabled: bool,
) -> None:
    calls = _install_generation_fakes(
        monkeypatch,
        [_chunk("D2", "нерелевантный фрагмент")],
    )
    client = _Langfuse() if langfuse_enabled else None
    monkeypatch.setattr("rag.langfuse.init_langfuse", lambda: client)

    with caplog.at_level(logging.INFO, logger="rag_app"):
        result = traced_answer(Q01, strategy="structure_aware", top_k=3)

    assert result["refused"] is False
    assert result["answer"] == "Ответ из нормы."
    assert len(calls) == 1
    assert caplog.text.count(PIPELINE_LOG) == 1

    if langfuse_enabled:
        assert result["trace_id"]
        assert client is not None
        assert client.names == [
            "rag_answer",
            "embed_query",
            "retrieve",
            "generate",
        ]
    else:
        assert result["trace_id"] is None


@pytest.mark.parametrize("langfuse_enabled", [False, True])
def test_generation_calls_model_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    langfuse_enabled: bool,
) -> None:
    calls = _install_generation_fakes(
        monkeypatch,
        [_chunk("D1", "Фрагмент нормы.")],
    )
    client = _Langfuse() if langfuse_enabled else None
    monkeypatch.setattr("rag.langfuse.init_langfuse", lambda: client)

    with caplog.at_level(logging.INFO, logger="rag_app"):
        result = traced_answer(
            "Какие документы принимаются по результатам?",
            strategy="structure_aware",
            top_k=3,
        )

    assert result["refused"] is False
    assert result["answer"] == "Ответ из нормы."
    assert len(calls) == 1
    assert caplog.text.count(PIPELINE_LOG) == 1

    if langfuse_enabled:
        assert client is not None
        assert client.names == [
            "rag_answer",
            "embed_query",
            "retrieve",
            "generate",
        ]
    else:
        assert result["trace_id"] is None
