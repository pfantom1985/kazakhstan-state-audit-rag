import os
import secrets
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from logging_config import logger
from rag import answer as rag_answer
from rag.langfuse import score_answer, traced_answer

load_dotenv()

Strategy = Literal["structure_aware", "fixed_size"]


class AnswerRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4_000,
        examples=["Что является целью государственного аудита?"],
    )
    strategy: Strategy = "structure_aware"


class SourceItem(BaseModel):
    document_id: str
    source: str
    section: str | None = None
    start_page: str | int | None = None
    end_page: str | int | None = None
    distance: float | None = None
    content: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    trace_id: str | None = None
    refused: bool | None = None
    language: str | None = None


class FeedbackRequest(BaseModel):
    trace_id: str = Field(min_length=1)
    score: int = Field(ge=0, le=1)
    comment: str | None = Field(
        default=None,
        max_length=1_000,
    )


API_KEY_HEADER_NAME = "X-API-Key"

API_KEY_HEADER = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    auto_error=False,
)

RAG_API_KEY = os.getenv("RAG_API_KEY", "").strip()

cors_origins_raw = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:8501,http://127.0.0.1:8501",
)

CORS_ORIGINS = [
    origin.strip()
    for origin in cors_origins_raw.split(",")
    if origin.strip()
]


def require_api_key(
    api_key: str | None = Security(API_KEY_HEADER),
) -> str:
    """
    Проверяет X-API-Key для рабочих RAG endpoints.
    Если RAG_API_KEY не задан, API остаётся доступным только
    для локальной разработки. Для deploy это считается ошибкой.
    """
    if not RAG_API_KEY:
        if os.getenv("ENVIRONMENT", "development") == "production":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="RAG_API_KEY не задан в production окружении.",
            )
        return ""

    if not api_key or not secrets.compare_digest(
        api_key,
        RAG_API_KEY,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )

    return api_key


app = FastAPI(
    title="Kazakhstan State Audit RAG API",
    version="0.1.0",
    description=(
        "RAG API по документам государственного аудита "
        "и финансового контроля Республики Казахстан."
    ),
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=[
        "Content-Type",
        API_KEY_HEADER_NAME,
    ],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/answer", response_model=AnswerResponse)
def create_answer(
    payload: AnswerRequest,
    _: str = Depends(require_api_key),
) -> AnswerResponse:
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Поле question не должно быть пустым.",
        )

    logger.info(
        "RAG запрос: question=%s, strategy=%s",
        question[:200],
        payload.strategy,
    )

    try:
        result = rag_answer(
            question=question,
            strategy=payload.strategy,
        )

        logger.info(
            "RAG ответ: sources_count=%d, answer_length=%d",
            len(result.get("sources", [])),
            len(result.get("answer", "")),
        )

        return AnswerResponse(
            answer=result["answer"],
            sources=result["sources"],
            trace_id=result.get("trace_id"),
            refused=result.get("refused"),
            language=result.get("language"),
        )

    except FileNotFoundError as error:
        logger.exception("Не найден обязательный файл: %s", error)
        raise HTTPException(
            status_code=500,
            detail=f"Не найден обязательный файл: {error}",
        ) from error

    except ValueError as error:
        logger.exception("Ошибка валидации: %s", error)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Неожиданная ошибка при обработке RAG-запроса")
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка при обработке RAG-запроса: {type(error).__name__}",
        ) from error


@app.post("/feedback")
def create_feedback(
    payload: FeedbackRequest,
    _: str = Depends(require_api_key),
) -> dict[str, str]:
    try:
        score_answer(
            trace_id=payload.trace_id,
            score=payload.score,
            comment=payload.comment,
        )

        return {"status": "ok"}

    except Exception as error:
        logger.exception("Ошибка при сохранении feedback")

        raise HTTPException(
            status_code=500,
            detail=(
                "Не удалось сохранить оценку: "
                f"{type(error).__name__}"
            ),
        ) from error