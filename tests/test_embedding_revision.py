"""Ревизия e5-base пинится в загрузчик. Веса и индекс не трогаем."""

from rag.chunking import load_passage_tokenizer
from rag.embeddings import (
    EMBEDDING_REVISION,
    PINNED_EMBEDDING_MODEL,
    load_embedding_model,
    pinned_revision,
)


def test_pinned_revision_is_the_local_snapshot() -> None:
    assert EMBEDDING_REVISION == "d128750597153bb5987e10b1c3493a34e5a4502a"
    assert pinned_revision(PINNED_EMBEDDING_MODEL) == EMBEDDING_REVISION
    assert pinned_revision("BAAI/bge-m3") is None


def test_loader_passes_pinned_revision(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _Model:
        def __init__(self, name: str, **kwargs: object) -> None:
            captured["name"] = name
            captured.update(kwargs)

    monkeypatch.setattr("rag.embeddings.EMBEDDING_MODEL", PINNED_EMBEDDING_MODEL)
    monkeypatch.setattr("rag.embeddings.SentenceTransformer", _Model)
    monkeypatch.setattr("rag.embeddings.resolve_device", lambda: "cpu")
    load_embedding_model.cache_clear()

    load_embedding_model()

    assert captured["name"] == PINNED_EMBEDDING_MODEL
    assert captured["revision"] == EMBEDDING_REVISION
    load_embedding_model.cache_clear()


def test_tokenizer_requests_the_same_revision(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _Tokenizer:
        pass

    def _from_pretrained(name: str, **kwargs: object) -> _Tokenizer:
        captured["name"] = name
        captured.update(kwargs)
        return _Tokenizer()

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        _from_pretrained,
    )
    monkeypatch.setattr("rag.embeddings.EMBEDDING_MODEL", PINNED_EMBEDDING_MODEL)
    load_passage_tokenizer.cache_clear()

    tokenizer = load_passage_tokenizer()

    assert captured["name"] == PINNED_EMBEDDING_MODEL
    assert captured["revision"] == EMBEDDING_REVISION
    assert captured["local_files_only"] is True
    assert tokenizer.model_max_length == 10**12
    load_passage_tokenizer.cache_clear()
