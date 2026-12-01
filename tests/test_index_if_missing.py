import rag.index as index_mod


class _Collection:
    def __init__(self, count: int) -> None:
        self._count = count
        self.name = "kazakhstan_state_audit_structure_aware"

    def count(self) -> int:
        return self._count


class _Client:
    def __init__(self, count: int) -> None:
        self.count = count
        self.deleted: list[str] = []

    def get_collection(self, name: str) -> _Collection:
        if self.count <= 0:
            raise RuntimeError("missing")
        return _Collection(self.count)

    def delete_collection(self, name: str) -> None:
        self.deleted.append(name)


def test_if_missing_skips_nonempty_collection(monkeypatch) -> None:
    client = _Client(634)
    loaded: list[str] = []

    monkeypatch.setattr(
        index_mod.chromadb,
        "PersistentClient",
        lambda **kwargs: client,
    )
    monkeypatch.setattr(
        index_mod,
        "load_embedding_model",
        lambda: loaded.append("model"),
    )

    index_mod.build_index(strategy="structure_aware", if_missing=True)

    assert loaded == []
    assert client.deleted == []


def test_if_missing_loads_model_when_collection_absent(monkeypatch) -> None:
    client = _Client(0)

    monkeypatch.setattr(
        index_mod.chromadb,
        "PersistentClient",
        lambda **kwargs: client,
    )

    def _stop_before_encode():
        raise RuntimeError("model load")

    monkeypatch.setattr(index_mod, "load_embedding_model", _stop_before_encode)

    try:
        index_mod.build_index(strategy="fixed_size", if_missing=True)
    except RuntimeError as exc:
        assert str(exc) == "model load"
    else:
        raise AssertionError("empty collection must rebuild")
