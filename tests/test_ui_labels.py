"""Подписи UI. Streamlit не запускается."""

from pathlib import Path

from ui.labels import (
    format_feedback_comment,
    format_page_label,
    source_note_for_answer,
)

APP_PATH = Path(__file__).resolve().parents[1] / "ui" / "app.py"


def test_page_label_follows_ui_language() -> None:
    assert format_page_label(4, 4, "стр.") == "стр. 4"
    assert format_page_label(3, 5, "стр.") == "стр. 3–5"
    assert format_page_label(2, None, "б.") == "б. 2"
    assert format_page_label(None, 8, "p.") == "p. 8"
    assert format_page_label(1, 2, "p.") == "p. 1–2"


def test_feedback_comment_uses_ui_prefixes() -> None:
    kazakh = format_feedback_comment("Себеп", "Басқа", "Пікір", "  аз  ")
    russian = format_feedback_comment("Причина", "Другое", "Комментарий", "")

    assert kazakh == "Себеп: Басқа\nПікір: аз"
    assert russian == "Причина: Другое"
    assert "Reason:" not in kazakh
    assert "Comment:" not in kazakh


def test_source_note_only_for_kz_and_en() -> None:
    assert source_note_for_answer("kz") is True
    assert source_note_for_answer("en") is True
    assert source_note_for_answer("ru") is False
    assert source_note_for_answer(None) is False
    assert source_note_for_answer("kk") is False


def test_ui_copy_is_in_text_dictionary() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    kazakh = source.split('"KZ": {', 1)[1].split('"RU": {', 1)[0]

    assert "chunking" not in kazakh.lower()
    assert '"page_abbr": "б."' in kazakh
    assert '"page_abbr": "стр."' in source
    assert '"page_abbr": "p."' in source
    assert 'f"стр.' not in source
    assert 'f"Reason:' not in source
    assert 'f"Comment:' not in source
    assert 'help="Refresh API status"' not in source
    assert 'help=t["refresh_help"]' in source
    assert 't["local_failure"]' in source
    assert "({http_exc})" not in source
    assert "translate" not in source
    assert 'answer_language=item.get("language")' in source
