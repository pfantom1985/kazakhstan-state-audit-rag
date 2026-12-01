"""Адрес UI берётся только из RAG_API_URL."""

from pathlib import Path

from ui.api_url import DEFAULT_API_URL, resolve_api_url

APP_PATH = Path(__file__).resolve().parents[1] / "ui" / "app.py"


def test_empty_url_falls_back_to_localhost() -> None:
    assert resolve_api_url(None) == DEFAULT_API_URL
    assert resolve_api_url("   ") == DEFAULT_API_URL


def test_configured_url_is_stripped() -> None:
    assert resolve_api_url("http://rag-api:8000/") == "http://rag-api:8000"


def test_ui_does_not_accept_a_typed_host() -> None:
    source = APP_PATH.read_text(encoding="utf-8")

    assert "st.text_input" not in source
    assert "call_rag_answer" not in source
    assert "rag_answer" not in source
    assert 'f"{API_URL}/answer"' in source
    assert 'f"{API_URL}/feedback"' in source or "api_url=API_URL" in source
