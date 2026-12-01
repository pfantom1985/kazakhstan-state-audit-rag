from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Literal, Tuple

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

from logging_config import logger as app_logger
from rag.chunking import article_numbers_in_text
from rag.embeddings import embed_query, load_embedding_model
from rag.hybrid import bm25_scores, hybrid_enabled, rrf_fuse

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")
STRUCT_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION",
    "kazakhstan_state_audit_structure_aware",
)
FIXED_COLLECTION_NAME = "kazakhstan_state_audit_fixed"

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

TOP_K_MIN = 1
TOP_K_MAX = 10
_DEFAULT_TOP_K = 3
_DEFAULT_CANDIDATE_K = 10


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int
    candidate_k: int
    max_distance: float | None


def _parse_bounded_int(
    raw: str,
    *,
    name: str,
    default: int,
    low: int,
    high: int | None,
) -> int:
    text = raw.strip()
    if not text:
        value = default
    else:
        try:
            value = int(text)
        except ValueError as exc:
            raise ValueError(f"{name} должен быть целым числом") from exc

    if value < low or (high is not None and value > high):
        if high is None:
            limit = f"не меньше {low}"
        else:
            limit = f"от {low} до {high}"
        raise ValueError(f"{name} должен быть {limit}")
    return value


def parse_retrieval_settings(
    top_k_raw: str = "",
    candidate_raw: str = "",
    distance_raw: str = "",
) -> RetrievalSettings:
    """Единственный разбор RAG_TOP_K, RAG_CANDIDATE_K и RAG_MAX_DISTANCE."""
    top_k = _parse_bounded_int(
        top_k_raw,
        name="RAG_TOP_K",
        default=_DEFAULT_TOP_K,
        low=TOP_K_MIN,
        high=TOP_K_MAX,
    )
    candidate_k = _parse_bounded_int(
        candidate_raw,
        name="RAG_CANDIDATE_K",
        default=_DEFAULT_CANDIDATE_K,
        low=1,
        high=None,
    )
    if candidate_k < top_k:
        raise ValueError("RAG_CANDIDATE_K не может быть меньше RAG_TOP_K")

    distance_text = distance_raw.strip()
    if not distance_text:
        max_distance = None
    else:
        try:
            max_distance = float(distance_text)
        except ValueError as exc:
            raise ValueError("RAG_MAX_DISTANCE должен быть числом") from exc
        if max_distance < 0:
            raise ValueError("RAG_MAX_DISTANCE не может быть отрицательным")

    return RetrievalSettings(
        top_k=top_k,
        candidate_k=candidate_k,
        max_distance=max_distance,
    )


_RETRIEVAL = parse_retrieval_settings(
    os.getenv("RAG_TOP_K", ""),
    os.getenv("RAG_CANDIDATE_K", ""),
    os.getenv("RAG_MAX_DISTANCE", ""),
)
TOP_K = _RETRIEVAL.top_k
CANDIDATE_K = _RETRIEVAL.candidate_k
MAX_DISTANCE = _RETRIEVAL.max_distance
RAG_HYBRID_ENABLED = hybrid_enabled(os.getenv("RAG_HYBRID", ""))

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

# LRU переводов. Пустая строка не сохраняется.
_TRANSLATION_CACHE_MAX = 256
_translation_cache: OrderedDict[Tuple[str, str], str] = OrderedDict()
AnswerLanguage = Literal["ru", "kz", "en"]
_KK_CYRILLIC = ("қ", "ң", "ғ", "ә", "ө", "ү", "ұ", "һ", "і")
_KK_LATIN_MARKERS = ("memleket", "maqsat", "qandai", "qazaq")
_ANSWER_LANGUAGE_NAME = {
    "ru": "русском языке (ru)",
    "kz": "казахском языке (kz)",
    "en": "английском языке (en)",
}

# Данные последнего answer() для спанов Langfuse. В ответ пользователю не входят.
_pipeline_trace: ContextVar[Dict[str, Any] | None] = ContextVar(
    "rag_pipeline_trace",
    default=None,
)
_query_vector_dim: ContextVar[int | None] = ContextVar(
    "rag_query_vector_dim",
    default=None,
)
_system_prompt_version: ContextVar[str] = ContextVar(
    "rag_system_prompt_version",
    default="system.md@local",
)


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
        raw_distance = chunk.get("distance", 0.0)
        if isinstance(raw_distance, (int, float)):
            distance = float(raw_distance)
        else:
            distance = 0.0
        retrieval_order = chunk.get("retrieval_order")
        scored.append(
            {
                "idx": idx,
                "text": text,
                "distance": distance,
                "retrieval_order": retrieval_order,
                "chunk": chunk,
            }
        )

    scored.sort(
        key=lambda item: (
            item["retrieval_order"] is None,
            item["retrieval_order"]
            if item["retrieval_order"] is not None
            else item["distance"],
            item["idx"],
        )
    )

    used_indices: List[int] = []
    total_tokens = 0
    parts: List[str] = []

    for item in scored:
        chunk = item["chunk"]
        header = (
            f"doc_id={chunk.get('doc_id') or chunk.get('document_id') or ''}\n"
            f"doc_title={chunk.get('doc_title') or chunk.get('source') or ''}\n"
            f"article={chunk.get('article') or ''}\n"
            f"source_url={chunk.get('source_url') or ''}\n"
        )
        body = f"{header}{item['text']}"
        candidate_tokens = total_tokens + _estimate_tokens(body)
        if candidate_tokens > max_tokens:
            break

        total_tokens = candidate_tokens
        used_indices.append(item["idx"])
        source_id = f"S{len(used_indices)}"
        parts.append(
            f"<source id=\"{source_id}\">\n"
            f"{body}\n"
            "</source>"
        )

    context_text = "\n\n---\n\n".join(parts)
    return context_text, used_indices


def last_pipeline_trace() -> Dict[str, Any]:
    return _pipeline_trace.get() or {}


def _usage_details(response: Any) -> Dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}

    details: Dict[str, int] = {}
    for source_name, target_name in (
        ("prompt_tokens", "input"),
        ("completion_tokens", "output"),
        ("total_tokens", "total"),
    ):
        value = getattr(usage, source_name, None)
        if value is not None:
            details[target_name] = value
    return details


def _optional_page(value: Any) -> int | None:
    if value in (None, "", 0):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number or None


def _chunk_previews(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "document_id": chunk.get("document_id"),
            "doc_id": chunk.get("doc_id"),
            "doc_title": chunk.get("doc_title"),
            "source_url": chunk.get("source_url"),
            "section_title": chunk.get("section_title"),
            "article": chunk.get("article"),
            "chunk_id": chunk.get("chunk_id"),
            "distance": chunk.get("distance"),
            "text_preview": chunk.get("text", "")[:600],
        }
        for chunk in chunks
    ]


def _remember_trace(trace: Dict[str, Any]) -> None:
    _pipeline_trace.set(trace)
    app_logger.info(
        "RAG pipeline: answer strategy=%s top_k=%s language=%s",
        trace["strategy"],
        trace["top_k"],
        trace["language"],
    )


def _resolve_top_k(top_k: int | None) -> int:
    if top_k is None:
        return TOP_K
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k должен быть целым числом от 1 до 10")
    if not TOP_K_MIN <= top_k <= TOP_K_MAX:
        raise ValueError("top_k должен быть целым числом от 1 до 10")
    return top_k


@lru_cache(maxsize=1)
def _corpus_source_urls() -> Dict[str, str]:
    """source_url из meta корпуса. Старый индекс этих полей не хранит."""
    urls: Dict[str, str] = {}
    corpus_dir = os.path.join(BASE_DIR, "data", "corpus")
    if not os.path.isdir(corpus_dir):
        return urls
    for name in os.listdir(corpus_dir):
        if not name.endswith(".meta.json"):
            continue
        path = os.path.join(corpus_dir, name)
        try:
            with open(path, encoding="utf-8") as handle:
                meta = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict):
            continue
        document_id = str(meta.get("doc_id") or meta.get("document_id") or "")
        source_url = str(meta.get("source_url") or "")
        if document_id and source_url:
            urls[document_id] = source_url
    return urls


def _chunk_from_hit(
    doc: str,
    meta: Dict[str, Any],
    distance: float | None,
    chunk_id: str = "",
) -> Dict[str, Any]:
    rounded = None if distance is None else round(float(distance), 6)
    document_id = str(meta.get("doc_id") or meta.get("document_id") or "")
    doc_title = str(meta.get("doc_title") or meta.get("source") or "")
    source_url = str(meta.get("source_url") or "")
    if not source_url and document_id:
        source_url = _corpus_source_urls().get(document_id, "")
    stored_chunk_id = str(meta.get("chunk_id") or chunk_id or "")
    article = str(meta.get("article") or "")
    articles = str(meta.get("articles") or "")
    if not article:
        numbers = article_numbers_in_text(doc)
        if numbers:
            article = numbers[0]
            if not articles:
                articles = ",".join(numbers)
    return {
        "text": doc,
        "document_id": document_id,
        "doc_id": document_id,
        "source": doc_title,
        "doc_title": doc_title,
        "source_url": source_url,
        "chunk_id": stored_chunk_id,
        "section_type": meta.get("section_type", ""),
        "section_title": meta.get("section_title", ""),
        "part": meta.get("part", ""),
        "chapter": meta.get("chapter", ""),
        "article": article,
        "articles": articles,
        "section": meta.get("section_title") or meta.get("section_type") or "",
        "start_page": _optional_page(meta.get("start_page")),
        "end_page": _optional_page(meta.get("end_page")),
        "distance": rounded,
    }


def _append_source_summary(
    chunk: Dict[str, Any],
    sources_summary: List[str],
    seen_sources: set,
) -> None:
    source_key = (
        chunk["document_id"],
        chunk["section_type"],
        chunk["section_title"],
        chunk["article"],
    )
    if source_key in seen_sources:
        return
    seen_sources.add(source_key)
    sources_summary.append(
        f"doc={chunk['document_id']}, "
        f"type={chunk['section_type']}, "
        f"title={chunk['section_title']}, "
        f"article={chunk['article']}, "
        f"distance={chunk['distance']}"
    )


def _bm25_hits(
    collection: Any,
    query: str,
    depth: int,
) -> List[Tuple[str, str, Dict[str, Any]]]:
    payload = collection.get(include=["documents", "metadatas"])
    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    records: List[Tuple[str, str, Dict[str, Any]]] = []
    texts: List[str] = []
    for index, chunk_id in enumerate(ids):
        document = documents[index] if index < len(documents) else ""
        if not isinstance(document, str) or not document:
            continue
        meta = metadatas[index] if index < len(metadatas) else {}
        records.append((str(chunk_id), document, meta or {}))
        texts.append(document)

    scores = bm25_scores(query, texts)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    hits: List[Tuple[str, str, Dict[str, Any]]] = []
    for index in order:
        if scores[index] <= 0:
            break
        hits.append(records[index])
        if len(hits) >= depth:
            break
    return hits


def _retrieve_hybrid(
    collection: Any,
    query: str,
    docs: List[str],
    metas: List[Dict[str, Any]],
    distances: List[float],
    chunk_ids: List[str],
    *,
    top_k: int,
    depth: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    payload: Dict[str, Tuple[str, Dict[str, Any], float | None]] = {}
    vector_ranking: List[str] = []
    for doc, meta, distance, chunk_id in zip(docs, metas, distances, chunk_ids):
        if not chunk_id:
            continue
        numeric = float(distance)
        if chunk_id not in payload:
            payload[chunk_id] = (doc, meta or {}, numeric)
        if MAX_DISTANCE is not None and numeric > MAX_DISTANCE:
            continue
        if chunk_id not in vector_ranking:
            vector_ranking.append(chunk_id)
    vector_ranking = vector_ranking[:depth]

    bm25_ranking: List[str] = []
    for chunk_id, doc, meta in _bm25_hits(collection, query, depth):
        if chunk_id not in payload:
            payload[chunk_id] = (doc, meta or {}, None)
        if chunk_id not in bm25_ranking:
            bm25_ranking.append(chunk_id)

    fused = rrf_fuse([vector_ranking, bm25_ranking])[:top_k]
    app_logger.info(
        "RAG hybrid: vector=%d bm25=%d returned=%d",
        len(vector_ranking),
        len(bm25_ranking),
        len(fused),
    )

    chunks: List[Dict[str, Any]] = []
    sources_summary: List[str] = []
    seen_sources: set = set()
    for order, chunk_id in enumerate(fused):
        doc, meta, distance = payload[chunk_id]
        chunk = _chunk_from_hit(doc, meta, distance, chunk_id)
        chunk["retrieval_order"] = order
        chunks.append(chunk)
        _append_source_summary(chunk, sources_summary, seen_sources)
    return chunks, sources_summary


def retrieve_chunks(
    question: str,
    strategy: Strategy = "structure_aware",
    top_k: int | None = None,
    candidate_k: int | None = None,
    normalize_query: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Выполняет retrieval в Chroma.
    - запрашивает candidate_k кандидатов;
    - при заданном RAG_MAX_DISTANCE удаляет слабые результаты;
    - сортирует по distance (меньше — ближе);
    - при RAG_HYBRID=1 сливает этот ранг с BM25 через RRF;
    - возвращает не более top_k лучших chunks;
    - возвращает human-readable summary источников.
    
    Если normalize_query=True и вопрос не на русском, выполняется
    нормализация на русский язык для улучшения recall.
    """
    top_k = _resolve_top_k(top_k)
    if candidate_k is None:
        candidate_k = CANDIDATE_K

    _query_vector_dim.set(None)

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
    if query_vectors:
        _query_vector_dim.set(len(query_vectors[0]))

    result = collection.query(
        query_embeddings=query_vectors,
        n_results=effective_candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    docs_rows = result.get("documents", []) or []
    metas_rows = result.get("metadatas", []) or []
    distances_rows = result.get("distances", []) or []
    ids_rows = result.get("ids") or []

    candidates: List[Tuple[str, Dict[str, Any], float, str]] = []
    for row_index, (docs, metas, distances) in enumerate(
        zip(docs_rows, metas_rows, distances_rows)
    ):
        row_ids = ids_rows[row_index] if row_index < len(ids_rows) else []
        row_ids = row_ids or []
        for hit_index, (doc, meta, distance) in enumerate(
            zip(docs or [], metas or [], distances or [])
        ):
            chunk_id = ""
            if hit_index < len(row_ids):
                chunk_id = str(row_ids[hit_index])
            candidates.append((doc, meta or {}, float(distance), chunk_id))

    candidates.sort(key=lambda item: item[2])

    docs = []
    metas = []
    distances = []
    chunk_ids = []
    seen_candidate_ids = set()

    for doc, meta, distance, chunk_id in candidates:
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
        chunk_ids.append(chunk_id)

    if RAG_HYBRID_ENABLED and any(chunk_ids):
        return _retrieve_hybrid(
            collection,
            query_texts[0],
            docs,
            metas,
            distances,
            chunk_ids,
            top_k=top_k,
            depth=effective_candidate_k,
        )

    chunks: List[Dict[str, Any]] = []
    sources_summary: List[str] = []
    seen_sources: set = set()

    for doc, meta, distance, chunk_id in zip(
        docs, metas, distances, chunk_ids
    ):
        meta = meta or {}
        numeric_distance = float(distance)

        if MAX_DISTANCE is not None and numeric_distance > MAX_DISTANCE:
            continue

        chunk = _chunk_from_hit(doc, meta, numeric_distance, chunk_id)
        chunks.append(chunk)
        _append_source_summary(chunk, sources_summary, seen_sources)

        if len(chunks) >= top_k:
            break

    return chunks, sources_summary


def load_system_prompt() -> str:
    """
    Загружает system prompt из Langfuse: system / production.
    prompts/system.md используется только как обязательный local snapshot и fallback.
    """
    from rag.prompts import load_system_prompt as load_langfuse_system_prompt

    prompt_text, version = load_langfuse_system_prompt()
    _system_prompt_version.set(version)
    return prompt_text


def _judge_prompt_version() -> str:
    """Версия judge / production. Судья в генерацию ответа не вызывается."""
    from rag.prompts import load_judge_prompt

    _, version = load_judge_prompt()
    return version


def build_rag_messages(
    question: str,
    context_text: str,
    *,
    language: AnswerLanguage,
) -> List[Dict[str, str]]:
    """
    Формирует messages для OpenAI:
    - system prompt;
    - русский retrieved context;
    - исходный вопрос и явный код языка ответа.
    """
    system_prompt = load_system_prompt()
    glossary = load_glossary()

    if context_text:
        context_block = (
            "<retrieved_context>\n"
            "The following excerpts are the ONLY allowed source of truth.\n"
            "They stay in Russian.\n\n"
            f"{context_text}\n"
            "</retrieved_context>"
        )
    else:
        context_block = (
            "<retrieved_context>\n"
            "No retrieved context was found.\n"
            "</retrieved_context>"
        )

    question_block = (
        f"Ответь строго на {_ANSWER_LANGUAGE_NAME[language]}. "
        "Фрагменты в retrieved_context — на русском, их не переводи. "
        "Термины бери из глоссария. "
        "Если контекста недостаточно, откажись и ничего не выдумывай.\n\n"
        f"<glossary>\n{glossary}\n</glossary>\n\n"
        f"<user_question>\n{question}\n</user_question>"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context_block},
        {"role": "user", "content": question_block},
    ]


def _is_cyrillic(char: str) -> bool:
    return "\u0400" <= char <= "\u04ff" or "\u0500" <= char <= "\u052f"


def _detect_question_language(question: str) -> AnswerLanguage:
    lowered = question.strip().lower()
    if any(marker in lowered for marker in _KK_CYRILLIC):
        return "kz"
    if any(marker in lowered for marker in _KK_LATIN_MARKERS):
        return "kz"

    cyrillic = sum(1 for char in lowered if _is_cyrillic(char))
    latin = sum(1 for char in lowered if "a" <= char <= "z")

    if latin and not cyrillic:
        return "en"
    if cyrillic and not latin:
        return "ru"
    if not latin and not cyrillic:
        return "ru"
    # Смешение: маркеры kz уже отсечены выше.
    # Одна кириллическая буква или преобладание латиницы не делает текст русским.
    if cyrillic <= 1 or latin > cyrillic:
        return "en"
    return "ru"


def _resolve_answer_language(
    question: str,
    language: str | None,
) -> AnswerLanguage:
    """Селектор UI даёт ru|kz|en. Иначе язык берётся из текста вопроса."""
    if isinstance(language, str):
        code = language.strip().lower()
        if code == "ru":
            return "ru"
        if code == "kz":
            return "kz"
        if code == "en":
            return "en"
    return _detect_question_language(question)


@lru_cache(maxsize=1)
def load_glossary() -> str:
    path = os.path.join(BASE_DIR, "prompts", "glossary.md")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as handle:
        return handle.read().strip()


def _cached_translation(key: Tuple[str, str]) -> str | None:
    value = _translation_cache.get(key)
    if value is None:
        return None
    _translation_cache.move_to_end(key)
    return value


def _store_translation(key: Tuple[str, str], value: str) -> None:
    cleaned = value.strip()
    if not cleaned:
        return
    _translation_cache[key] = cleaned
    _translation_cache.move_to_end(key)
    while len(_translation_cache) > _TRANSLATION_CACHE_MAX:
        _translation_cache.popitem(last=False)



def _translate_to_russian(question: str, lang: AnswerLanguage) -> str:
    """
    Переводит вопрос на русский для retrieval.
    Русский вопрос возвращается как есть. Пустой перевод не кэшируется.
    """
    if lang == "ru":
        return question

    cache_key = (question, f"to_ru_{lang}")
    cached = _cached_translation(cache_key)
    if cached is not None:
        logger.info(
            "CACHE HIT (to_ru): lang=%s question_len=%d translation_len=%d",
            lang,
            len(question),
            len(cached),
        )
        return cached

    client = load_openai_client()
    glossary = load_glossary()
    system_instruction = (
        "Ты — переводчик вопросов пользователя на русский язык. "
        "Переводи максимально буквально, сохраняя термины и структуру. "
        "Не добавляй внешних знаний, предположений или пояснений. "
        "Возвращай только перевод, без кавычек и дополнительного текста. "
        "Латинский казахский (memleket, maqsat, qandai, qazaq) — это не английский.\n\n"
        f"Глоссарий:\n{glossary}"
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
    logger.info(
        "TRANSLATE (to_ru): lang=%s question_len=%d translation_len=%d",
        lang,
        len(question),
        len(translation),
    )
    if not translation:
        return question
    _store_translation(cache_key, translation)
    return translation


def _translate_from_russian(text: str, to_lang: str) -> str:
    """
    Второй перевод ответа. answer() его не вызывает.
    """
    if to_lang == "ru":
        return text
    if to_lang not in ("kz", "en"):
        return text

    cache_key = (text, f"from_ru_{to_lang}")
    cached = _cached_translation(cache_key)
    if cached is not None:
        logger.info(
            "CACHE HIT (from_ru): lang=%s source_len=%d translation_len=%d",
            to_lang,
            len(text),
            len(cached),
        )
        return cached

    client = load_openai_client()

    system_prompt = (
        "Ты профессиональный переводчик. Переведи текст с русского на целевой язык, "
        "сохраняя смысл, терминологию и стиль. Не добавляй пояснений, только перевод."
    )

    if to_lang == "kz":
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
    logger.info(
        "TRANSLATE (from_ru): lang=%s source_len=%d translation_len=%d",
        to_lang,
        len(text),
        len(result),
    )
    _store_translation(cache_key, result)
    return result


def refusal_message(language: Literal["ru", "kz", "en"]) -> str:
    """Return a deterministic out-of-scope/insufficient-context refusal."""
    messages = {
        "ru": (
            "В предоставленных фрагментах документов недостаточно информации "
            "для точного ответа на этот вопрос."
        ),
        "kz": (
            "Берілген құжаттар үзінділерінде бұл сұраққа нақты жауап беруге "
            "жеткілікті ақпарат жоқ."
        ),
        "en": (
            "The provided document excerpts do not contain enough information "
            "to answer this question accurately."
        ),
    }
    return messages[language]


def _context_chunks(
    chunks: List[Dict[str, Any]],
    used_indices: List[int],
) -> List[Dict[str, Any]]:
    return [chunks[index] for index in used_indices]


def _cited_chunk_ids(
    context_chunks: List[Dict[str, Any]],
    used_source_ids: List[str],
) -> List[str]:
    """chunk_id из контекста по S1, S2, ... Коды модели сюда не копируются."""
    cited: List[str] = []
    for source_id in used_source_ids:
        if not source_id.startswith("S"):
            continue
        try:
            position = int(source_id[1:]) - 1
        except ValueError:
            continue
        if not 0 <= position < len(context_chunks):
            continue
        chunk_id = str(context_chunks[position].get("chunk_id") or "")
        if chunk_id and chunk_id not in cited:
            cited.append(chunk_id)
    return cited


def _attach_pipeline_fields(
    result: Dict[str, Any],
    *,
    retrieved_chunks: List[Dict[str, Any]],
    context_chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    cited = _cited_chunk_ids(
        context_chunks,
        list(result.get("used_source_ids") or []),
    )
    result["retrieved_chunks"] = retrieved_chunks
    result["context_chunks"] = context_chunks
    result["cited_chunk_ids"] = cited
    return result


def _public_refusal(language: str) -> Dict[str, Any]:
    result_answer = refusal_message(language)
    logger.info("REFUSAL: %s [%s]", result_answer[:80], language)
    return {
        "language": language,
        "answer": result_answer,
        "refused": True,
        "used_source_ids": [],
        "sources": [],
    }


def _grounded_source_ids(raw_ids: Any, source_count: int) -> List[str]:
    if not isinstance(raw_ids, list):
        return []

    valid = {f"S{index}" for index in range(1, source_count + 1)}
    kept: List[str] = []
    for item in raw_ids:
        if isinstance(item, str) and item in valid and item not in kept:
            kept.append(item)
    return kept


def _model_language(parsed: Any) -> AnswerLanguage | None:
    """Код language из JSON модели. Принимаются только ru, kz и en."""
    if not isinstance(parsed, dict):
        return None
    raw = parsed.get("language")
    if not isinstance(raw, str):
        return None
    code = raw.strip().lower()
    if code == "ru":
        return "ru"
    if code == "kz":
        return "kz"
    if code == "en":
        return "en"
    return None


def _answer_from_llm_payload(
    parsed: Any,
    *,
    language: str,
    chunks: List[Dict[str, Any]],
    used_indices: List[int],
) -> Dict[str, Any]:
    """
    Превращает JSON модели в публичный ответ.
    У содержательного ответа language берётся из JSON модели.
    Нет объекта, нет текста или нет реального id источника — отказ
    на языке вопроса, не на коде из битого JSON.
    """
    if not isinstance(parsed, dict):
        return _public_refusal(language)

    raw_answer = parsed.get("answer")
    answer_text = raw_answer.strip() if isinstance(raw_answer, str) else ""

    refused_flag = parsed.get("refused")
    if not isinstance(refused_flag, bool):
        lowered = answer_text.lower()
        refused_flag = (
            "недостаточно информации" in lowered or "insufficient" in lowered
        )

    if refused_flag or not answer_text:
        return _public_refusal(language)

    used_source_ids = _grounded_source_ids(
        parsed.get("used_source_ids"),
        len(used_indices),
    )
    if not used_source_ids:
        return _public_refusal(language)

    return {
        "answer": answer_text,
        "language": _model_language(parsed) or language,
        "refused": False,
        "sources": _build_sources_payload(
            chunks,
            used_indices,
            allowed_source_ids=used_source_ids,
        ),
        "used_source_ids": used_source_ids,
    }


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

        document_id = str(
            chunk.get("doc_id") or chunk.get("document_id") or ""
        )
        doc_title = str(chunk.get("doc_title") or chunk.get("source") or "")
        source_url = str(chunk.get("source_url") or "")
        if not source_url and document_id:
            source_url = _corpus_source_urls().get(document_id, "")
        sources.append(
            {
                "document_id": document_id,
                "doc_id": document_id,
                "source": doc_title,
                "doc_title": doc_title,
                "source_url": source_url,
                "chunk_id": str(chunk.get("chunk_id") or ""),
                "section_type": chunk.get("section_type", ""),
                "section_title": chunk.get("section_title", ""),
                "part": chunk.get("part", ""),
                "chapter": chunk.get("chapter", ""),
                "article": chunk.get("article", ""),
                "articles": chunk.get("articles", ""),
                "section": chunk.get("section")
                or chunk.get("section_title")
                or "",
                "start_page": _optional_page(chunk.get("start_page")),
                "end_page": _optional_page(chunk.get("end_page")),
                "distance": chunk.get("distance"),
                "content": chunk.get("text", ""),
            }
        )

    return sources


def answer(
    question: str,
    strategy: Strategy = "structure_aware",
    top_k: int | None = None,
    language: str | None = None,
) -> Dict[str, Any]:
    """
    Retrieval и корпус остаются русскими.
    Генерация одна: исходный вопрос и явный язык ответа ru|kz|en.
    У содержательного ответа поле language берётся из JSON модели.
    """
    original_question = question
    question_lang = _detect_question_language(original_question)
    answer_lang = _resolve_answer_language(original_question, language)
    russian_question = _translate_to_russian(
        original_question,
        question_lang,
    )
    _query_vector_dim.set(None)
    _system_prompt_version.set("system.md@local")
    resolved_top_k = _resolve_top_k(top_k)

    chunks, sources_summary = retrieve_chunks(
        question=russian_question,
        strategy=strategy,
        top_k=resolved_top_k,
        candidate_k=CANDIDATE_K,
        normalize_query=False,
    )
    trace: Dict[str, Any] = {
        "processing_question": russian_question,
        "language": answer_lang,
        "strategy": strategy,
        "top_k": resolved_top_k,
        "vector_dim": _query_vector_dim.get(),
        "chunks_count": len(chunks),
        "sources_summary": sources_summary,
        "chunks_preview": _chunk_previews(chunks),
        "messages": None,
        "generated_text": None,
        "usage": {},
        "context_tokens_est": None,
        "used_chunks_count": None,
    }

    context_text, used_indices = _build_context_with_budget(
        chunks,
        max_tokens=MAX_CONTEXT_TOKENS,
    )

    client = load_openai_client()
    messages = build_rag_messages(
        original_question,
        context_text,
        language=answer_lang,
    )

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = (response.choices[0].message.content or "").strip()
    try:
        parsed: Any = _parse_llm_json_response(content)
    except (ValueError, json.JSONDecodeError):
        parsed = None

    trace["messages"] = messages
    trace["generated_text"] = content
    trace["usage"] = _usage_details(response)
    trace["context_tokens_est"] = _estimate_tokens(context_text)
    trace["used_chunks_count"] = len(used_indices)
    result = _answer_from_llm_payload(
        parsed,
        language=answer_lang,
        chunks=chunks,
        used_indices=used_indices,
    )
    context_chunks = _context_chunks(chunks, used_indices)
    _attach_pipeline_fields(
        result,
        retrieved_chunks=chunks,
        context_chunks=context_chunks,
    )
    trace["language"] = result["language"]
    trace["retrieved_chunks"] = result["retrieved_chunks"]
    trace["context_chunks"] = result["context_chunks"]
    trace["cited_chunk_ids"] = result["cited_chunk_ids"]
    trace["answer"] = result["answer"]
    trace["system_prompt_version"] = _system_prompt_version.get()
    trace["judge_prompt_version"] = _judge_prompt_version()
    _remember_trace(trace)
    return result
