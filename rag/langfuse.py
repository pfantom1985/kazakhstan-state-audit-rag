from __future__ import annotations

import os
from typing import Any, Dict
from uuid import uuid4

from dotenv import load_dotenv
from langfuse import Langfuse

from logging_config import logger
from rag.agent import (
    CHAT_MODEL,
    Strategy,
    answer,
    last_pipeline_trace,
)

load_dotenv()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-base",
)

MAX_CONTEXT_TOKENS = 8000


def init_langfuse() -> Langfuse | None:
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    base_url = os.getenv(
        "LANGFUSE_BASE_URL",
        "https://cloud.langfuse.com",
    )

    if not public_key or not secret_key:
        logger.warning(
            "Langfuse keys не заданы: трассировка отключена."
        )
        return None

    try:
        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
        )
        logger.info("Langfuse SDK инициализирован.")
        return client
    except Exception:
        logger.exception("Не удалось инициализировать Langfuse.")
        return None


def _record_pipeline_spans(langfuse: Langfuse, trace: Dict[str, Any]) -> None:
    """Пишет спаны по уже посчитанному следу answer(), без повторной генерации."""
    processing_question = trace.get("processing_question", "")

    with langfuse.start_as_current_observation(
        name="embed_query",
        as_type="span",
        input={"question": processing_question},
    ) as embed_observation:
        embed_observation.update(
            output={
                "embedding_model": EMBEDDING_MODEL,
                "vector_dim": trace.get("vector_dim"),
                "processing_language": "ru",
            }
        )

    with langfuse.start_as_current_observation(
        name="retrieve",
        as_type="span",
        input={
            "question": processing_question,
            "strategy": trace.get("strategy"),
            "top_k": trace.get("top_k"),
        },
    ) as retrieve_observation:
        retrieve_observation.update(
            output={
                "chunks_count": trace.get("chunks_count", 0),
                "sources_summary": trace.get("sources_summary", []),
                "chunks": trace.get("chunks_preview", []),
            }
        )

    with langfuse.start_as_current_observation(
        name="generate",
        as_type="generation",
        model=CHAT_MODEL,
        input=trace.get("messages"),
        model_parameters={"temperature": 0},
    ) as generate_observation:
        usage = trace.get("usage") or None
        generate_observation.update(
            output=trace.get("generated_text"),
            usage_details=usage,
        )


def traced_answer(
    question: str,
    strategy: Strategy = "structure_aware",
    top_k: int | None = None,
    language: str | None = None,
) -> Dict[str, Any]:
    """
    Вызывает answer() и, если Langfuse настроен, записывает спаны
    embed_query, retrieve и generate по уже посчитанному следу.
    """
    langfuse = init_langfuse()
    result = answer(
        question=question,
        strategy=strategy,
        top_k=top_k,
        language=language,
    )
    trace = last_pipeline_trace()

    if langfuse is None:
        result["trace_id"] = None
        return result

    trace_id = uuid4().hex

    try:
        with langfuse.start_as_current_observation(
            name="rag_answer",
            as_type="span",
            input={
                "question": question,
                "processing_question": trace.get("processing_question"),
            },
            metadata={
                "chunking_strategy": strategy,
                "embedding_model": EMBEDDING_MODEL,
                "llm_model": CHAT_MODEL,
                "system_prompt_version": trace.get(
                    "system_prompt_version",
                    "system.md@local",
                ),
                "judge_prompt_version": trace.get(
                    "judge_prompt_version",
                    "judge.md@local",
                ),
                "top_k": trace.get("top_k", top_k),
                "max_context_tokens": MAX_CONTEXT_TOKENS,
                "language": trace.get("language"),
                "processing_language": "ru",
                "pipeline": "kazakhstan-state-audit-rag",
            },
            trace_context={"trace_id": trace_id},
        ) as root_observation:
            _record_pipeline_spans(langfuse, trace)
            result["trace_id"] = trace_id
            root_observation.update(
                output=result,
                metadata={
                    "context_tokens_est": trace.get("context_tokens_est"),
                    "used_chunks_count": trace.get("used_chunks_count"),
                    "processing_language": "ru",
                },
            )

        logger.info(
            "RAG trace завершён: trace_id=%s, strategy=%s, chunks=%d",
            trace_id,
            strategy,
            trace.get("chunks_count", 0),
        )
        return result

    except Exception:
        logger.exception("Ошибка в traced RAG pipeline")
        raise


def score_answer(
    trace_id: str,
    score: int,
    comment: str | None = None,
) -> None:
    """
    Отправляет пользовательскую оценку в Langfuse.
    score=1 — ответ полезен.
    score=0 — ответ не помог.
    """
    if score not in (0, 1):
        raise ValueError("score должен быть 0 или 1.")

    langfuse = init_langfuse()

    if langfuse is None:
        raise RuntimeError(
            "Langfuse недоступен: оценка не может быть сохранена."
        )

    try:
        langfuse.create_score(
            trace_id=trace_id,
            name="user_feedback",
            value=float(score),
            data_type="NUMERIC",
            comment=comment,
        )
        langfuse.flush()

        logger.info(
            "Feedback сохранён: trace_id=%s, score=%d",
            trace_id,
            score,
        )
    except Exception:
        logger.exception(
            "Не удалось сохранить feedback в Langfuse."
        )
        raise


def judge_answer(
    question: str,
    answer_text: str,
    expected_answer_points: list[str],
    context: str,
) -> Dict[str, Any]:
    """
    Оценка 0/1/2 по Langfuse Prompt judge / production.
    Только для evaluation. answer(), API и UI эту функцию не вызывают.
    """
    import json

    from rag.agent import load_openai_client
    from rag.prompts import load_judge_prompt

    judge_prompt, judge_prompt_version = load_judge_prompt()
    payload = {
        "question": question,
        "answer": answer_text,
        "expected_answer_points": expected_answer_points,
        "context": context,
    }
    messages = [
        {"role": "system", "content": judge_prompt},
        {
            "role": "user",
            "content": (
                "Оцени ответ. Верни только JSON.\n\n"
                + json.dumps(payload, ensure_ascii=False)
            ),
        },
    ]

    client = load_openai_client()
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
    )
    content = (response.choices[0].message.content or "").strip()
    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Judge returned invalid JSON: {content!r}") from exc

    score = result.get("score")
    if score not in (0, 1, 2):
        raise ValueError(f"Judge score must be 0, 1, or 2, got {score!r}")
    if not isinstance(result.get("reason"), str):
        raise ValueError("Judge response missing reason")

    return {
        "score": score,
        "reason": result["reason"],
        "judge_prompt_version": judge_prompt_version,
    }
