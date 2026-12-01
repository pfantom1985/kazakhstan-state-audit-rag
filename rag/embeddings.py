import logging
import os
from functools import lru_cache
from typing import Sequence

import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("rag_app")

load_dotenv()

PINNED_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
# Снимок Hub, которым собран локальный индекс. Другая ревизия требует пересборки.
EMBEDDING_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    PINNED_EMBEDDING_MODEL,
).strip() or PINNED_EMBEDDING_MODEL


def pinned_revision(model_name: str) -> str | None:
    """Ревизия только у зафиксированной модели. Чужое имя из env её не получает."""
    if model_name == PINNED_EMBEDDING_MODEL:
        return EMBEDDING_REVISION
    return None


def embedding_model_label() -> str:
    revision = pinned_revision(EMBEDDING_MODEL)
    if revision is None:
        return EMBEDDING_MODEL
    return f"{EMBEDDING_MODEL}@{revision}"

EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "").strip().lower()

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def resolve_device() -> str:
    """
    Определяет устройство для embedding-модели.
    Приоритет:
    1. Значение EMBEDDING_DEVICE из .env.
    2. MPS для Apple Silicon.
    3. CUDA при наличии NVIDIA GPU.
    4. CPU как безопасный fallback.
    """
    if EMBEDDING_DEVICE:
        return EMBEDDING_DEVICE

    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """
    Загружает embedding-модель ровно один раз в рамках Python-процесса.
    Повторные вызовы возвращают тот же объект модели из памяти.
    """
    device = resolve_device()

    revision = pinned_revision(EMBEDDING_MODEL)
    logger.info(
        "Загружаем embedding-модель %s rev=%s на устройстве %s ...",
        EMBEDDING_MODEL,
        revision,
        device,
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=device,
        revision=revision,
    )

    logger.info(
        "Embedding-модель %s rev=%s успешно загружена на %s.",
        EMBEDDING_MODEL,
        revision,
        device,
    )

    return model


def prepare_query(question: str) -> str:
    """
    Добавляет рекомендуемый префикс query: для E5 embedding-моделей.
    """
    normalized_question = question.strip()

    if not normalized_question:
        raise ValueError("Вопрос не должен быть пустым.")

    if normalized_question.lower().startswith(QUERY_PREFIX):
        return normalized_question

    return f"{QUERY_PREFIX}{normalized_question}"


def prepare_passage(text: str) -> str:
    """
    Добавляет рекомендуемый префикс passage: для E5 embedding-моделей.
    Эту функцию следует использовать при построении Chroma-индекса,
    если она ещё не применяется в вашем index-building pipeline.
    """
    normalized_text = text.strip()

    if not normalized_text:
        raise ValueError("Текст passage не должен быть пустым.")

    if normalized_text.lower().startswith(PASSAGE_PREFIX):
        return normalized_text

    return f"{PASSAGE_PREFIX}{normalized_text}"


def embed_query(
    model: SentenceTransformer,
    question: str,
) -> list[float]:
    """
    Создаёт embedding для пользовательского вопроса.
    Возвращает обычный list[float], пригодный для Chroma query_embeddings.
    """
    prepared_question = prepare_query(question)

    vector = model.encode(
        prepared_question,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    return vector.tolist()


def embed_passages(
    model: SentenceTransformer,
    passages: Sequence[str],
    batch_size: int = 32,
) -> list[list[float]]:
    """
    Создаёт embeddings для списка документов / chunks.
    Используйте при построении или пересборке Chroma-коллекции.
    """
    if not passages:
        return []

    prepared_passages = [
        prepare_passage(passage)
        for passage in passages
    ]

    vectors = model.encode(
        prepared_passages,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    return vectors.tolist()


def clear_embedding_model_cache() -> None:
    """
    Сбрасывает кеш embedding-модели.
    Нужна только для тестов или при явной смене модели/устройства
    без перезапуска Python-процесса.
    """
    load_embedding_model.cache_clear()
    logger.info("Кеш embedding-модели очищен.")