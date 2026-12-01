import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_url import resolve_api_url
from labels import (
    format_feedback_comment,
    format_page_label,
    source_note_for_answer,
)

API_URL = resolve_api_url(os.getenv("RAG_API_URL"))

DEFAULT_API_KEY = os.getenv("RAG_CLIENT_API_KEY", "")

_UI_TO_ANSWER_LANGUAGE = {
    "KZ": "kz",
    "RU": "ru",
    "EN": "en",
}

TEXT = {
    "KZ": {
        "title": "Қазақстан мемлекеттік аудиті бойынша RAG-көмекші",
        "subtitle": (
            "Қазақстан Республикасының мемлекеттік аудит және "
            "қаржылық бақылау құжаттарына негізделген жауаптар."
        ),
        "feedback": "Жауапты бағалаңыз",
        "helpful": "Пайдалы",
        "not_helpful": "Көмектеспеді",
        "feedback_sent": "Рақмет, баға сақталды.",
        "feedback_error": "Бағаны сақтау мүмкін болмады.",

        "feedback_reason": "Жауап неге көмектеспеді?",
        "feedback_reason_placeholder": "Себебін таңдаңыз",
        "feedback_comment": "Пікір",
        "feedback_comment_placeholder": "Жауапта не жетіспегенін жазыңыз",
        "send_feedback": "Бағаны жіберу",
        "cancel_feedback": "Бас тарту",
        "reason_irrelevant_sources": "Дереккөздер сұраққа сәйкес емес",
        "reason_not_enough_sources": "Дереккөздер жеткіліксіз",
        "reason_incorrect_answer": "Жауап дәл емес немесе қате",
        "reason_too_general": "Жауап тым жалпы",
        "reason_no_answer": "Жауапта қажетті ақпарат жоқ",
        "reason_other": "Басқа",

        "language": "Интерфейс тілі",
        "strategy": "Бөлу стратегиясы",
        "structure_aware": "Құрылымды ескеретін бөлу",
        "fixed_size": "Тұрақты өлшемді бөлу",
        "page_abbr": "б.",
        "reason_prefix": "Себеп",
        "refresh_help": "API күйін жаңарту",
        "local_failure": "API-ге жергілікті қосылу сәтсіз аяқталды.",
        "source_language_note": "Дереккөз фрагменті құжат тілінде.",
        "api_url": "API мекенжайы",
        "clear_history": "Тарихты тазарту",
        "history_cleared": "Диалог тарихы тазартылды.",
        "placeholder": "Мысалы: Мемлекеттік аудиттің мақсаты қандай?",
        "sources": "Қолданылған дереккөздер",
        "no_sources": "Дереккөздер табылмады.",
        "api_error": "API-ге қосылу мүмкін болмады.",
        "request_error": "Жауапты алу кезінде қате шықты.",
        "empty_question": "Сұрақты енгізіңіз.",
        "strategy_used": "Стратегия",
        "time": "Уақыт",
        "api_status": "API күйі",
        "api_online": "API қолжетімді",
        "api_offline": "API қолжетімсіз",
        "welcome": (
            "Сұрағыңызды жазыңыз. Жауап құжаттардан табылған "
            "фрагменттерге негізделеді."
        ),
    },
    "RU": {
        "title": "RAG-помощник по государственному аудиту Казахстана",
        "subtitle": (
            "Ответы на основе документов по государственному аудиту "
            "и финансовому контролю Республики Казахстан."
        ),
        "feedback": "Оцените ответ",
        "helpful": "Полезно",
        "not_helpful": "Не помогло",
        "feedback_sent": "Спасибо, оценка сохранена.",
        "feedback_error": "Не удалось сохранить оценку.",

        "feedback_reason": "Почему ответ не помог?",
        "feedback_reason_placeholder": "Выберите причину",
        "feedback_comment": "Комментарий",
        "feedback_comment_placeholder": "Опишите, чего не хватило в ответе",
        "send_feedback": "Отправить оценку",
        "cancel_feedback": "Отмена",
        "reason_irrelevant_sources": "Источники нерелевантны вопросу",
        "reason_not_enough_sources": "Недостаточно источников",
        "reason_incorrect_answer": "Ответ неточный или неверный",
        "reason_too_general": "Ответ слишком общий",
        "reason_no_answer": "Ответ не содержит нужной информации",
        "reason_other": "Другое",

        "language": "Язык интерфейса",
        "strategy": "Стратегия chunking",
        "page_abbr": "стр.",
        "reason_prefix": "Причина",
        "refresh_help": "Обновить статус API",
        "local_failure": "Локальный сбой при обращении к API.",
        "source_language_note": "Фрагмент источника на языке документа.",
        "structure_aware": "Chunking с учётом структуры",
        "fixed_size": "Chunking фиксированного размера",
        "api_url": "Адрес API",
        "clear_history": "Очистить историю",
        "history_cleared": "История диалога очищена.",
        "placeholder": "Например: Какова цель государственного аудита?",
        "sources": "Использованные источники",
        "no_sources": "Источники не найдены.",
        "api_error": "Не удалось подключиться к API.",
        "request_error": "При получении ответа произошла ошибка.",
        "empty_question": "Введите вопрос.",
        "strategy_used": "Стратегия",
        "time": "Время",
        "api_status": "Статус API",
        "api_online": "API доступен",
        "api_offline": "API недоступен",
        "welcome": (
            "Введите вопрос. Ответ будет сформирован только на основе "
            "фрагментов, найденных в документах."
        ),
    },
    "EN": {
        "title": "Kazakhstan State Audit RAG Assistant",
        "subtitle": (
            "Answers grounded in Kazakhstan state-audit and "
            "financial-control documents."
        ),
        "feedback": "Rate this answer",
        "helpful": "Helpful",
        "not_helpful": "Not helpful",
        "feedback_sent": "Thank you, your rating was saved.",
        "feedback_error": "Could not save the rating.",

        "feedback_reason": "Why was the answer not helpful?",
        "feedback_reason_placeholder": "Select a reason",
        "feedback_comment": "Comment",
        "feedback_comment_placeholder": "Describe what was missing from the answer",
        "send_feedback": "Send rating",
        "cancel_feedback": "Cancel",
        "reason_irrelevant_sources": "Sources are irrelevant to the question",
        "reason_not_enough_sources": "Not enough sources",
        "reason_incorrect_answer": "Answer is inaccurate or incorrect",
        "reason_too_general": "Answer is too general",
        "reason_no_answer": "The answer lacks the required information",
        "reason_other": "Other",

        "language": "Interface language",
        "strategy": "Chunking strategy",
        "page_abbr": "p.",
        "reason_prefix": "Reason",
        "refresh_help": "Refresh API status",
        "local_failure": "Local failure while contacting the API.",
        "source_language_note": (
            "The source fragment is in the document language."
        ),
        "structure_aware": "Structure-aware chunking",
        "fixed_size": "Fixed-size chunking",
        "api_url": "API URL",
        "clear_history": "Clear history",
        "history_cleared": "Conversation history cleared.",
        "placeholder": "For example: What is the purpose of state audit?",
        "sources": "Retrieved sources",
        "no_sources": "No sources found.",
        "api_error": "Could not connect to the API.",
        "request_error": "An error occurred while retrieving the answer.",
        "empty_question": "Enter a question.",
        "strategy_used": "Strategy",
        "time": "Time",
        "api_status": "API status",
        "api_online": "API is available",
        "api_offline": "API is unavailable",
        "welcome": (
            "Enter a question. The answer will be grounded only in "
            "fragments retrieved from the document collection."
        ),
    },
}


def api_headers() -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
    }

    if DEFAULT_API_KEY:
        headers["X-API-Key"] = DEFAULT_API_KEY

    return headers


def init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "api_is_available" not in st.session_state:
        st.session_state.api_is_available = None

    if "feedback_form_for" not in st.session_state:
        st.session_state.feedback_form_for = None


def check_api_health(api_url: str) -> bool:
    try:
        response = requests.get(
            f"{api_url.rstrip('/')}/health",
            timeout=3,
        )
        return response.ok
    except requests.RequestException:
        return False


def get_error_message(
    response: requests.Response,
    default_message: str,
) -> str:
    try:
        detail = response.json().get("detail")
        return str(detail) if detail else default_message
    except ValueError:
        return default_message


def send_feedback(
    api_url: str,
    trace_id: str,
    score: int,
    comment: str | None = None,
) -> bool:
    try:
        response = requests.post(
            f"{api_url}/feedback",
            headers=api_headers(),
            json={
                "trace_id": trace_id,
                "score": score,
                "comment": comment,
            },
            timeout=20,
        )
        return response.ok
    except requests.RequestException:
        return False


def render_sources(
    sources: list[dict[str, Any]],
    text: dict[str, str],
    message_index: int | None = None,
    answer_language: str | None = None,
) -> None:
    if source_note_for_answer(answer_language):
        st.caption(text["source_language_note"])

    st.caption(text["sources"])

    if not sources:
        st.info(text["no_sources"])
        return

    for source_index, source_item in enumerate(sources, start=1):
        source_name = source_item.get("source") or ""
        section = source_item.get("section") or ""
        start_page = source_item.get("start_page") or None
        end_page = source_item.get("end_page") or None
        content = source_item.get("content") or ""
        distance = source_item.get("distance")

        distance_label = (
            f", distance: {distance:.4f}"
            if isinstance(distance, (int, float))
            else ""
        )

        title_parts = [f"{source_index}. {source_name}"]

        if section:
            title_parts.append(str(section))

        page_label = ""
        if start_page is not None or end_page is not None:
            page_label = format_page_label(
                start_page,
                end_page,
                text["page_abbr"],
            )

        metadata_parts = []
        if page_label:
            metadata_parts.append(page_label)
        if distance_label:
            metadata_parts.append(distance_label.removeprefix(", "))

        title = " — ".join(title_parts)
        if metadata_parts:
            title += f" ({', '.join(metadata_parts)})"

        with st.expander(
            title,
            expanded=False,
        ):
            doc_id = source_item.get("doc_id") or source_item.get(
                "document_id", ""
            )
            st.caption(f"doc_id: {doc_id}")
            article = source_item.get("article") or ""
            chunk_id = source_item.get("chunk_id") or ""
            if article or chunk_id:
                st.caption(
                    " | ".join(
                        part
                        for part in (
                            f"article: {article}" if article else "",
                            f"chunk_id: {chunk_id}" if chunk_id else "",
                        )
                        if part
                    )
                )
            source_url = source_item.get("source_url") or ""
            if source_url:
                st.caption(source_url)

            if isinstance(distance, (int, float)):
                st.caption(f"Chroma distance: {distance:.6f}")

            st.markdown(content)


def render_feedback(
    api_url: str,
    trace_id: str | None,
    item: dict[str, Any],
    text: dict[str, str],
    message_index: int,
) -> None:
    if not trace_id:
        return

    feedback_key = f"feedback_{message_index}"

    if trace_id and not item.get("feedback_sent", False):
        st.caption(text["feedback"])

        col_helpful, col_not_helpful = st.columns(2)

        with col_helpful:
            if st.button(
                    f"👍 {text['helpful']}",
                    key=f"helpful_{message_index}",
                    use_container_width=True,
            ):
                sent = send_feedback(
                    api_url=api_url,
                    trace_id=trace_id,
                    score=1,
                )

                if sent:
                    item["feedback_sent"] = True
                    item["feedback_score"] = 1
                    st.session_state.feedback_form_for = None
                    st.success(text["feedback_sent"])
                    st.rerun()
                else:
                    st.error(text["feedback_error"])

        with col_not_helpful:
            if st.button(
                    f"👎 {text['not_helpful']}",
                    key=f"not_helpful_{message_index}",
                    use_container_width=True,
            ):
                st.session_state.feedback_form_for = feedback_key
                st.rerun()

        if st.session_state.feedback_form_for == feedback_key:
            reasons = {
                "irrelevant_sources": text["reason_irrelevant_sources"],
                "not_enough_sources": text["reason_not_enough_sources"],
                "incorrect_answer": text["reason_incorrect_answer"],
                "too_general": text["reason_too_general"],
                "no_answer": text["reason_no_answer"],
                "other": text["reason_other"],
            }

            with st.form(key=f"feedback_form_{message_index}"):
                selected_reason = st.selectbox(
                    text["feedback_reason"],
                    options=list(reasons.keys()),
                    format_func=lambda key: reasons[key],
                )

                user_comment = st.text_area(
                    text["feedback_comment"],
                    placeholder=text["feedback_comment_placeholder"],
                    max_chars=1000,
                )

                col_send, col_cancel = st.columns(2)

                send_clicked = col_send.form_submit_button(
                    text["send_feedback"],
                    use_container_width=True,
                )

                cancel_clicked = col_cancel.form_submit_button(
                    text["cancel_feedback"],
                    use_container_width=True,
                )

                if cancel_clicked:
                    st.session_state.feedback_form_for = None
                    st.rerun()

                if send_clicked:
                    reason_text = reasons[selected_reason]
                    comment = format_feedback_comment(
                        text["reason_prefix"],
                        reason_text,
                        text["feedback_comment"],
                        user_comment,
                    )

                    sent = send_feedback(
                        api_url=api_url,
                        trace_id=trace_id,
                        score=0,
                        comment=comment,
                    )

                    if sent:
                        item["feedback_sent"] = True
                        item["feedback_score"] = 0
                        item["feedback_comment"] = comment
                        st.session_state.feedback_form_for = None
                        st.success(text["feedback_sent"])
                        st.rerun()
                    else:
                        st.error(text["feedback_error"])


def format_time(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%H:%M:%S")
    except ValueError:
        return timestamp


st.set_page_config(
    page_title="Kazakhstan State Audit RAG",
    page_icon="📚",
    layout="centered",
)

init_session_state()

with st.sidebar:
    language = st.selectbox(
        "Language / Язык / Тіл",
        options=["KZ", "RU", "EN"],
        index=1,
    )

    t = TEXT[language]

    st.divider()

    strategy = st.selectbox(
        t["strategy"],
        options=["structure_aware", "fixed_size"],
        format_func=lambda item: t[item],
    )

    st.caption(f"{t['api_url']}: `{API_URL}`")

    if st.button("↻", help=t["refresh_help"]):
        st.session_state.api_is_available = check_api_health(API_URL)

    if st.session_state.api_is_available is None:
        st.session_state.api_is_available = check_api_health(API_URL)

    status_label = (
        t["api_online"]
        if st.session_state.api_is_available
        else t["api_offline"]
    )
    status_kind = (
        "success"
        if st.session_state.api_is_available
        else "error"
    )
    getattr(st, status_kind)(f"{t['api_status']}: {status_label}")

    st.divider()

    if st.button(
        t["clear_history"],
        use_container_width=True,
    ):
        st.session_state.chat_history = []
        st.session_state.feedback_form_for = None
        st.toast(t["history_cleared"])
        st.rerun()

    if st.session_state.chat_history:
        st.divider()
        st.caption("История / History / Тарих")
        for item_number, item in enumerate(
            st.session_state.chat_history,
            start=1,
        ):
            question_preview = " ".join(
                item.get("question", "").split()
            )[:72]
            st.caption(f"{item_number}. {question_preview}")

st.title(t["title"])
st.caption(t["subtitle"])

if not st.session_state.chat_history:
    st.info(t["welcome"])

for message_index, item in enumerate(st.session_state.chat_history):
    with st.chat_message("user"):
        st.write(item["question"])

    with st.chat_message("assistant"):
        st.markdown(item["answer"])

        col_strategy, col_time = st.columns(2)
        col_strategy.caption(
            f"{t['strategy_used']}: `{item['strategy']}`"
        )
        col_time.caption(
            f"{t['time']}: {format_time(item['timestamp'])}"
        )

        render_sources(
            sources=item["sources"],
            text=t,
            message_index=message_index,
            answer_language=item.get("language"),
        )

        render_feedback(
            api_url=API_URL,
            trace_id=item.get("trace_id"),
            item=item,
            text=t,
            message_index=message_index,
        )

question = st.chat_input(t["placeholder"])

if question:
    clean_question = question.strip()

    if not clean_question:
        st.warning(t["empty_question"])
        st.stop()

    with st.chat_message("user"):
        st.write(clean_question)

    with st.chat_message("assistant"):
        with st.spinner("..."):
            try:
                response = requests.post(
                    f"{API_URL}/answer",
                    headers=api_headers(),
                    json={
                        "question": clean_question,
                        "strategy": strategy,
                        "language": _UI_TO_ANSWER_LANGUAGE[language],
                    },
                    timeout=120,
                )
            except requests.RequestException:
                st.error(t["local_failure"])
                st.stop()

            if not response.ok:
                st.error(
                    get_error_message(
                        response=response,
                        default_message=t["request_error"],
                    )
                )
                st.stop()

            result = response.json()

            answer = result.get("answer", "")
            sources = result.get("sources", [])
            trace_id = result.get("trace_id")

            st.session_state.chat_history.append(
                {
                    "question": clean_question,
                    "answer": answer,
                    "sources": sources,
                    "strategy": strategy,
                    "language": _UI_TO_ANSWER_LANGUAGE[language],
                    "trace_id": trace_id,
                    "timestamp": datetime.now().isoformat(),
                    "feedback_sent": False,
                }
            )

            st.rerun()
