from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Literal, Tuple

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

from rag.embeddings import load_embedding_model, embed_query

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")
STRUCT_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION",
    "kazakhstan_state_audit_structure_aware",
)
FIXED_COLLECTION_NAME = "kazakhstan_state_audit_fixed"

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

DEFAULT_TOP_K = 3
DEFAULT_CANDIDATE_K = 10

raw_max_distance = os.getenv("RAG_MAX_DISTANCE", "").strip()
MAX_DISTANCE = float(raw_max_distance) if raw_max_distance else None

MAX_CONTEXT_TOKENS = 8000

Strategy = Literal["structure_aware", "fixed_size"]

# Логирование переводов
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s [RAG-TRANSLATE] %(levelname)s: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# In-memory кэш переводов
_translation_cache: Dict[Tuple[str, str], str] = {}



QUERY_EXPANSIONS = {
    "what is audit": "Что такое аудит?",
    "what is state audit": "Что такое государственный аудит?",
    "purpose of state audit": "Какова цель государственного аудита?",
    "what is the purpose of state audit": "Какова цель государственного аудита?",
    "мемлекеттік аудиттің мақсаты қандай": (
        "Какова цель государственного аудита?"
    ),
}


def load_openai_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY не задан в .env")
    return OpenAI(api_key=api_key)


def load_chroma_collection(strategy: Strategy):
    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    if strategy == "fixed_size":
        return client.get_collection(name=FIXED_COLLECTION_NAME)
    return client.get_collection(name=STRUCT_COLLECTION_NAME)


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _build_context_with_budget(
    chunks: List[Dict[str, Any]],
    *,
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> Tuple[str, List[int]]:
    """
    Формирует контекст из chunks с учётом лимита токенов.
    Если лимит превышен, отбрасывает наименее релевантные фрагменты.
    Возвращает итоговый текст и индексы использованных chunks.
    """
    if not chunks:
        return "", []

    scored = []
    for idx, chunk in enumerate(chunks):
        text = chunk.get("text", "")
        tokens = _estimate_tokens(text)
        distance = float(chunk.get("distance", 0.0))
        scored.append(
            {
                "idx": idx,
                "text": text,
                "tokens": tokens,
                "distance": distance,
            }
        )

    scored.sort(key=lambda item: item["distance"])

    used_indices: List[int] = []
    total_tokens = 0
    parts: List[str] = []

    for item in scored:
        candidate_tokens = total_tokens + item["tokens"]
        if candidate_tokens > max_tokens:
            break

        total_tokens = candidate_tokens
        used_indices.append(item["idx"])
        source_id = f"S{len(used_indices)}"
        parts.append(
            f"<source id=\"{source_id}\">\n"
            f"{item['text']}\n"
            "</source>"
        )

    context_text = "\n\n---\n\n".join(parts)
    return context_text, used_indices


def _query_expansion(question: str) -> str | None:
    normalized = " ".join(
        question.lower().strip().rstrip("?.!").split()
    )
    return QUERY_EXPANSIONS.get(normalized)


def retrieve_chunks(
    question: str,
    strategy: Strategy = "structure_aware",
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    normalize_query: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Выполняет retrieval в Chroma.
    - запрашивает candidate_k кандидатов;
    - при заданном RAG_MAX_DISTANCE удаляет слабые результаты;
    - сортирует по distance (меньше — ближе);
    - возвращает не более top_k лучших chunks;
    - возвращает human-readable summary источников.
    
    Если normalize_query=True и вопрос не на русском, выполняется
    нормализация на русский язык для улучшения recall.
    """
    # Нормализация запроса на русский язык для KZ/EN вопросов
    question_lang = _detect_question_language(question)
    
    if normalize_query and question_lang != "ru":
        russian_query = _translate_to_russian(question, question_lang)
        query_texts = [russian_query]  # используем только русский перевод для retrieval
    else:
        query_texts = [question]
    
    model = load_embedding_model()
    collection = load_chroma_collection(strategy)

    collection_count = collection.count()
    if collection_count == 0:
        return [], []

    effective_candidate_k = min(max(candidate_k, top_k), collection_count)

    query_vectors = [
        embed_query(model, query_text)
        for query_text in query_texts
    ]

    result = collection.query(
        query_embeddings=query_vectors,
        n_results=effective_candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    docs_rows = result.get("documents", []) or []
    metas_rows = result.get("metadatas", []) or []
    distances_rows = result.get("distances", []) or []

    candidates: List[Tuple[str, Dict[str, Any], float]] = []
    for docs, metas, distances in zip(
        docs_rows,
        metas_rows,
        distances_rows,
    ):
        for doc, meta, distance in zip(
            docs or [],
            metas or [],
            distances or [],
        ):
            candidates.append((doc, meta or {}, float(distance)))

    candidates.sort(key=lambda item: item[2])

    docs = []
    metas = []
    distances = []
    seen_candidate_ids = set()

    for doc, meta, distance in candidates:
        candidate_key = (
            meta.get("document_id", ""),
            meta.get("chunk_index", ""),
            doc,
        )
        if candidate_key in seen_candidate_ids:
            continue
        seen_candidate_ids.add(candidate_key)
        docs.append(doc)
        metas.append(meta)
        distances.append(distance)

    chunks: List[Dict[str, Any]] = []
    sources_summary: List[str] = []
    seen_sources = set()

    for doc, meta, distance in zip(docs, metas, distances):
        meta = meta or {}
        numeric_distance = float(distance)

        if MAX_DISTANCE is not None and numeric_distance > MAX_DISTANCE:
            continue

        chunk = {
            "text": doc,
            "document_id": meta.get("document_id", ""),
            "source": meta.get("source", ""),
            "section_type": meta.get("section_type", ""),
            "section_title": meta.get("section_title", ""),
            "part": meta.get("part", ""),
            "chapter": meta.get("chapter", ""),
            "article": meta.get("article", ""),
            "articles": meta.get("articles", ""),
            "distance": round(numeric_distance, 6),
        }
        chunks.append(chunk)

        source_key = (
            chunk["document_id"],
            chunk["section_type"],
            chunk["section_title"],
            chunk["article"],
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)
            sources_summary.append(
                f"doc={chunk['document_id']}, "
                f"type={chunk['section_type']}, "
                f"title={chunk['section_title']}, "
                f"article={chunk['article']}, "
                f"distance={chunk['distance']}"
            )

        if len(chunks) >= top_k:
            break

    return chunks, sources_summary


def load_system_prompt() -> str:
    """
    Загружает system prompt из Langfuse: system / production.
    prompts/system.md используется только как обязательный local snapshot и fallback.
    """
    from rag.prompts import load_system_prompt as load_langfuse_system_prompt

    prompt_text, _ = load_langfuse_system_prompt()
    return prompt_text


def build_rag_messages(
    question: str,
    context_text: str,
) -> List[Dict[str, str]]:
    """
    Формирует messages для OpenAI с разделением:
    - system prompt из prompts/system.md;
    - user message с retrieved context;
    - user message с вопросом.
    """
    system_prompt = load_system_prompt()

    if context_text:
        context_block = (
            "<retrieved_context>\n"
            "The following excerpts are the ONLY allowed source of truth.\n\n"
            f"{context_text}\n"
            "</retrieved_context>"
        )
    else:
        context_block = (
            "<retrieved_context>\n"
            "No retrieved context was found.\n"
            "</retrieved_context>"
        )

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": context_block,
        },
        {
            "role": "user",
            "content": (
                "Answer the following question using ONLY the retrieved context. "
                "If the context is insufficient, refuse to answer and do not invent "
                "any information. Respond strictly in the same language as the question.\n\n"
                f"<user_question>\n{question}\n</user_question>"
            ),
        },
    ]


def _detect_question_language(question: str) -> Literal["ru", "kk", "en"]:
    q = question.strip().lower()
    has_cyrillic = any("\u0400" <= ch <= "\u04ff" for ch in q)
    has_latin = any("a" <= ch <= "z" for ch in q)

    if has_latin and not has_cyrillic:
        return "en"

    if has_cyrillic:
        has_kz_markers = any(
            marker in q
            for marker in ("қ", "ң", "ғ", "ә", "ө", "ү", "ұ", "һ", "і")
        )
        if has_kz_markers:
            return "kk"
        return "ru"

    return "ru"



def _translate_to_russian(question: str, lang: Literal["ru", "kk", "en"]) -> str:
    """
    Переводит вопрос на русский язык через OpenAI.
    Для русских вопросов возвращает исходный текст без изменений.
    Перевод максимально буквальный, без добавления внешних знаний.
    Использует in-memory кэш и логирует переводы.
    """
    if lang == "ru":
        return question

    cache_key = (question, f"to_ru_{lang}")
    if cache_key in _translation_cache:
        logger.info("CACHE HIT (to_ru): %s -> %s", question, _translation_cache[cache_key])
        return _translation_cache[cache_key]

    client = load_openai_client()

    system_instruction = (
        "Ты — переводчик вопросов пользователя на русский язык. "
        "Переводи максимально буквально, сохраняя термины и структуру. "
        "Не добавляй внешних знаний, предположений или пояснений. "
        "Возвращай только перевод, без кавычек и дополнительного текста."
    )

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": f"Переведи на русский:\n{question}"},
        ],
        temperature=0,
    )

    translation = (response.choices[0].message.content or "").strip()
    result = translation if translation else question

    _translation_cache[cache_key] = result
    logger.info("TRANSLATE (to_ru): %s [%s] -> %s", question, lang, result)
    return result


def _translate_from_russian(text: str, to_lang: str) -> str:
    """
    Переводит текст с русского на целевой язык (kk/en).
    Для русского возвращает текст без изменений.
    Использует in-memory кэш и логирует переводы.
    """
    if to_lang == "ru":
        return text
    if to_lang not in ("kk", "en"):
        return text

    cache_key = (text, f"from_ru_{to_lang}")
    if cache_key in _translation_cache:
        logger.info("CACHE HIT (from_ru): %s -> %s", text[:80], _translation_cache[cache_key])
        return _translation_cache[cache_key]

    client = load_openai_client()

    system_prompt = (
        "Ты профессиональный переводчик. Переведи текст с русского на целевой язык, "
        "сохраняя смысл, терминологию и стиль. Не добавляй пояснений, только перевод."
    )

    if to_lang == "kk":
        target = "казахский"
    else:
        target = "английский"

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Переведи следующий текст на {target} язык:\n\n{text}",
        },
    ]

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0,
    )

    result = (response.choices[0].message.content or "").strip()
    _translation_cache[cache_key] = result
    logger.info(
        "TRANSLATE (from_ru): [%s] -> %s [%s]",
        text[:80],
        result[:80] if len(result) > 80 else result,
        to_lang,
    )
    return result


def refusal_message(language: Literal["ru", "kk", "en"]) -> str:
    """Return a deterministic out-of-scope/insufficient-context refusal."""
    messages = {
        "ru": (
            "В предоставленных фрагментах документов недостаточно информации "
            "для точного ответа на этот вопрос."
        ),
        "kk": (
            "Берілген құжаттар үзінділерінде бұл сұраққа нақты жауап беруге "
            "жеткілікті ақпарат жоқ."
        ),
        "en": (
            "The provided document excerpts do not contain enough information "
            "to answer this question accurately."
        ),
    }
    return messages[language]


def _parse_llm_json_response(text: str) -> Dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("Empty LLM response")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
        raise


def _build_sources_payload(
    chunks: List[Dict[str, Any]],
    used_indices: List[int],
    allowed_source_ids: List[str] | None = None,
) -> List[Dict[str, Any]]:
    """
    Формирует публичный список источников только по использованным chunks.
    """
    sources: List[Dict[str, Any]] = []
    seen = set()

    for position, idx in enumerate(used_indices, start=1):
        source_id = f"S{position}"

        if allowed_source_ids is not None and source_id not in allowed_source_ids:
            continue

        chunk = chunks[idx]
        source_key = (
            chunk.get("document_id", ""),
            chunk.get("section_type", ""),
            chunk.get("section_title", ""),
            chunk.get("article", ""),
            chunk.get("text", ""),
        )

        if source_key in seen:
            continue

        seen.add(source_key)

        sources.append(
            {
                "document_id": chunk.get("document_id", ""),
                "source": chunk.get("source", ""),
                "section_type": chunk.get("section_type", ""),
                "section_title": chunk.get("section_title", ""),
                "part": chunk.get("part", ""),
                "chapter": chunk.get("chapter", ""),
                "article": chunk.get("article", ""),
                "articles": chunk.get("articles", ""),
                "distance": chunk.get("distance"),
                "content": chunk.get("text", ""),
            }
        )

    return sources



def _has_direct_purpose_statement(chunks, query: str) -> bool:
    """
    Пропускает в LLM только подтверждённые вопросы о цели, определении
    или задачах государственного аудита. Для остальных вопросов дополнительный
    фильтр не применяется.
    """
    q = query.lower()

    purpose_or_definition = any(
        key in q
        for key in (
            "purpose", "цель", "мақсаты",
            "definition", "определение", "анықтам",
        )
    )
    tasks_question = any(
        key in q
        for key in (
            "task", "tasks", "задач", "міндет",
        )
    )

    if not (purpose_or_definition or tasks_question):
        return True

    asks_external = any(
        key in q
        for key in (
            "внешн", "external", "сыртқ",
        )
    )

    for chunk in chunks:
        title = (chunk.get("section_title") or "").lower()
        text_value = (chunk.get("text") or "").lower()

        if purpose_or_definition:
            if "целью государственного аудита является" in text_value:
                return True
            if (
                "цель государственного аудита" in text_value
                and "является" in text_value
                and "в целях государственного аудита" not in text_value
            ):
                return True

        if tasks_question:
            if asks_external:
                if (
                    "внешний государственный аудит" in text_value
                    and "задачами которого являются" in text_value
                ):
                    return True
            # Check for efficiency audit tasks
            if (
                "эффективност" in q  # вопрос об аудите эффективности
                and "задачами аудита эффективности являются" in text_value
            ):
                return True
            elif "задачами государственного аудита являются" in text_value:
                return True
            elif (
                "внешний государственный аудит" in text_value
                and "задачами которого являются" in text_value
            ):
                return True
            elif (
                "внутренний государственный аудит" in text_value
                and "задачами которого являются" in text_value
            ):
                return True

        if "аудита эффективности" in title and "государственного аудита" not in title:
            continue

    return False


def answer(
    question: str,
    strategy: Strategy = "structure_aware",
    top_k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """
    Основной метод RAG-помощника.

    Для казахских и английских вопросов основной RAG-цикл выполняется
    на русском языке: перевод вопроса -> retrieval -> проверка контекста
    -> генерация. Язык исходного вопроса сохраняется в ответе.
    """
    original_question = question
    question_lang = _detect_question_language(original_question)
    russian_question = _translate_to_russian(
        original_question,
        question_lang,
    )

    chunks, _ = retrieve_chunks(
        question=russian_question,
        strategy=strategy,
        top_k=top_k,
        normalize_query=False,
    )

    if not _has_direct_purpose_statement(chunks, russian_question):
        return {
            "language": question_lang,
            "answer": refusal_message(question_lang),
            "refused": True,
            "used_source_ids": [],
            "sources": [],
        }

    # Boost D1 chunk with "внешний государственный аудит, задачами которого являются"
    # to the front of the list so it gets the highest weight in context.
    for i, c in enumerate(chunks):
        doc_text = (c.get("text") or "").lower()
        if (
            c.get("document_id") == "D1"
            and "внешний государственный аудит" in doc_text
            and "задачами которого являются" in doc_text
        ):
            chunks.insert(0, chunks.pop(i))
            break

    context_text, used_indices = _build_context_with_budget(chunks)

    client = load_openai_client()
    messages = build_rag_messages(russian_question, context_text)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = (response.choices[0].message.content or "").strip()
    parsed = _parse_llm_json_response(content)

    if not isinstance(parsed, dict):
        raise ValueError("LLM response is not a JSON object")

    if "refused" not in parsed:
        parsed["refused"] = bool(
            "недостаточно информации" in parsed.get("answer", "").lower()
            or "insufficient" in parsed.get("answer", "").lower()
        )

    if "used_source_ids" not in parsed:
        parsed["used_source_ids"] = []

    refused = bool(parsed.get("refused", False))
    used_source_ids = parsed.get("used_source_ids", [])

    sources = (
        []
        if refused
        else _build_sources_payload(
            chunks,
            used_indices,
            allowed_source_ids=used_source_ids,
        )
    )

    if refused:
        # Отказ уже на языке вопроса, переводить не нужно
        result_answer = refusal_message(question_lang)
        logger.info("REFUSAL: %s [%s]", result_answer[:80], question_lang)
    else:
        raw_answer = parsed.get("answer", "")
        result_answer = _translate_from_russian(raw_answer, question_lang)

    return {
        "answer": result_answer,
        "language": question_lang,
        "refused": refused,
        "sources": sources,
        "used_source_ids": [] if refused else used_source_ids,
    }
