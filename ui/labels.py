"""Подписи интерфейса, которые не зависят от Streamlit."""


def format_page_label(
    start_page: int | None,
    end_page: int | None,
    abbreviation: str,
) -> str:
    if (
        start_page is not None
        and end_page is not None
        and start_page != end_page
    ):
        return f"{abbreviation} {start_page}–{end_page}"
    return f"{abbreviation} {start_page or end_page}"


def format_feedback_comment(
    reason_prefix: str,
    reason_text: str,
    comment_prefix: str,
    user_comment: str,
) -> str:
    comment = f"{reason_prefix}: {reason_text}"
    cleaned = user_comment.strip()
    if cleaned:
        comment += f"\n{comment_prefix}: {cleaned}"
    return comment


def source_note_for_answer(answer_language: str | None) -> bool:
    """Пометка только у ответа kz/en. Русский источник не переводится."""
    return answer_language in {"kz", "en"}
