"""Текущее поведение require_api_key. HTTP-сервер не поднимается."""

import pytest
from fastapi import HTTPException

from api.main import require_api_key


def test_valid_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.main.RAG_API_KEY", "test-key")

    assert require_api_key("test-key") == "test-key"


def test_invalid_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.main.RAG_API_KEY", "test-key")

    with pytest.raises(HTTPException) as exc_info:
        require_api_key("xxxx-key")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid or missing API key."


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.main.RAG_API_KEY", "test-key")

    with pytest.raises(HTTPException) as exc_info:
        require_api_key(None)

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid or missing API key."


def test_empty_server_key_is_misconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.main.RAG_API_KEY", "")
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        require_api_key("any-key")

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "RAG_API_KEY не задан."
