"""Адрес RAG API только из окружения, без ввода в интерфейсе."""

DEFAULT_API_URL = "http://127.0.0.1:8000"


def resolve_api_url(raw: str | None) -> str:
    value = (raw or "").strip().rstrip("/")
    return value or DEFAULT_API_URL
