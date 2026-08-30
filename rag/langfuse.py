from __future__ import annotations

import os
from typing import Any, Dict, List, Literal
from uuid import uuid4

from dotenv import load_dotenv
from langfuse import Langfuse

from logging_config import logger
from rag.agent import (
    _translate_to_russian,
    _translate_from_russian,
    _has_direct_purpose_statement,
    CHAT_MODEL,
    Strategy,
    answer,
    refusal_message,
    retrieve_chunks,
    load_system_prompt,
    build_rag_messages,
    _build_context_with_budget,
    _estimate_tokens,
    _detect_question_language,
)
from rag.embeddings import load_embedding_model, embed_query

load_dotenv()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-base",
)

DEFAULT_TOP_K = 3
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


def _extract_usage(response: Any) -> Dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}

    details: Dict[str, int] = {}
    input_tokens = getattr(usage, "prompt_tokens", None)
    output_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)

    if input_tokens is not None:
        details["input"] = input_tokens
    if output_tokens is not None:
        details["output"] = output_tokens
    if total_tokens is not None:
        details["total"] = total_tokens

    return details


def traced_answer(
    question: str,
    strategy: Strategy = "structure_aware",
    top_k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """
    Трассируемый RAG-пайплайн.

    Независимо от языка исходного вопроса retrieval и grounded-generation
    выполняются на русском языке, поскольку нормативный корпус русскоязычный.
    Перевод результата в EN/KZ допускается только после генерации ответа,
    основанного на retrieved context.
    """
    langfuse = init_langfuse()
    question_lang = _detect_question_language(question)
    russian_question = _translate_to_russian(question, question_lang)

    if langfuse is None:
        result = answer(
            question=question,
            strategy=strategy,
            top_k=top_k,
        )
        result["trace_id"] = None
        return result

    trace_id = uuid4().hex

    try:
        with langfuse.start_as_current_observation(
            name="rag_answer",
            as_type="span",
            input={
                "question": question,
                "processing_question": russian_question,
            },
            metadata={
                "chunking_strategy": strategy,
                "embedding_model": EMBEDDING_MODEL,
                "llm_model": CHAT_MODEL,
                "system_prompt_version": "system.md@local",
                "judge_prompt_version": "judge.md@local",
                "top_k": top_k,
                "max_context_tokens": MAX_CONTEXT_TOKENS,
                "language": question_lang,
                "processing_language": "ru",
                "pipeline": "kazakhstan-state-audit-rag",
            },
            trace_context={"trace_id": trace_id},
        ) as root_observation:

            with langfuse.start_as_current_observation(
                name="embed_query",
                as_type="span",
                input={"question": russian_question},
            ) as embed_observation:
                model = load_embedding_model()
                query_vector = embed_query(model, russian_question)
                embed_observation.update(
                    output={
                        "embedding_model": EMBEDDING_MODEL,
                        "vector_dim": len(query_vector),
                        "processing_language": "ru",
                    }
                )

            with langfuse.start_as_current_observation(
                name="retrieve",
                as_type="span",
                input={
                    "question": russian_question,
                    "strategy": strategy,
                    "top_k": top_k,
                },
            ) as retrieve_observation:
                chunks, sources_summary = retrieve_chunks(
                    question=russian_question,
                    strategy=strategy,
                    top_k=top_k,
                    normalize_query=False,
                )
                retrieve_observation.update(
                    output={
                        "chunks_count": len(chunks),
                        "sources_summary": sources_summary,
                        "chunks": [
                            {
                                "document_id": chunk.get("document_id"),
                                "section_title": chunk.get("section_title"),
                                "article": chunk.get("article"),
                                "distance": chunk.get("distance"),
                                "text_preview": chunk.get("text", "")[:600],
                            }
                            for chunk in chunks
                        ],
                    }
                )

            if not _has_direct_purpose_statement(chunks, russian_question):
                result = {
                    "answer": refusal_message(question_lang),
                    "language": question_lang,
                    "refused": True,
                    "sources": [],
                    "used_source_ids": [],
                    "trace_id": trace_id,
                }
                root_observation.update(output=result)
                return result

            context_text, used_indices = _build_context_with_budget(
                chunks,
                max_tokens=MAX_CONTEXT_TOKENS,
            )
            messages = build_rag_messages(russian_question, context_text)

            with langfuse.start_as_current_observation(
                name="generate",
                as_type="generation",
                model=CHAT_MODEL,
                input=messages,
                model_parameters={"temperature": 0},
            ) as generate_observation:
                client = answer.__globals__["load_openai_client"]()
                response = client.chat.completions.create(
                    model=CHAT_MODEL,
                    messages=messages,
                    temperature=0,
                    response_format={"type": "json_object"},
                )
                generated_text = (
                    response.choices[0].message.content or ""
                ).strip()
                generate_observation.update(
                    output=generated_text,
                    usage_details=_extract_usage(response),
                )

            import json as _json
            try:
                parsed = _json.loads(generated_text)
            except Exception:
                start_json = generated_text.find("{")
                end_json = generated_text.rfind("}") + 1
                parsed = (
                    _json.loads(generated_text[start_json:end_json])
                    if start_json != -1 and end_json > start_json
                    else {}
                )

            result_refused = bool(parsed.get("refused", False))
            result_used_ids = parsed.get("used_source_ids", [])

            if result_refused:
                result_answer = refusal_message(question_lang)
                result_used_ids = []
                sources = []
            else:
                raw_answer = parsed.get("answer", "")
                result_answer = _translate_from_russian(raw_answer, question_lang)
                from rag.agent import _build_sources_payload
                sources = _build_sources_payload(
                    chunks,
                    used_indices,
                    allowed_source_ids=result_used_ids,
                )

            result = {
                "answer": result_answer,
                "language": question_lang,
                "refused": result_refused,
                "sources": sources,
                "used_source_ids": result_used_ids,
                "trace_id": trace_id,
            }

            root_observation.update(
                output=result,
                metadata={
                    "context_tokens_est": _estimate_tokens(context_text),
                    "used_chunks_count": len(used_indices),
                    "processing_language": "ru",
                },
            )

            logger.info(
                "RAG trace завершён: trace_id=%s, strategy=%s, chunks=%d",
                trace_id,
                strategy,
                len(chunks),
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
    expected_topic: str,
    expected_answer_points: list[str],
    allowed_sources: list[str],
    retrieved_sources: list[dict[str, Any]],
    context: str,
    answer_text: str,
) -> Dict[str, Any]:
    """
    Оценивает ответ с помощью Langfuse Prompt judge / production.
    Предназначена для evaluation-пайплайна и тестов, а не для UI-запросов.
    """
    import json

    from rag.agent import load_openai_client
    from rag.prompts import load_judge_prompt

    judge_prompt, judge_prompt_version = load_judge_prompt()

    payload = {
        "question": question,
        "expected_topic": expected_topic,
        "expected_answer_points": expected_answer_points,
        "allowed_sources": allowed_sources,
        "retrieved_sources": retrieved_sources,
        "context": context,
        "answer": answer_text,
    }

    messages = [
        {"role": "system", "content": judge_prompt},
        {
            "role": "user",
            "content": (
                "Оцени ответ строго по правилам system prompt. "
                "Верни только JSON.\n\n"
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
        raise ValueError(
            f"Judge returned invalid JSON: {content!r}"
        ) from exc

    required = {
        "context_relevance",
        "answer_faithfulness",
        "answer_relevance",
        "final_verdict",
        "reason",
    }
    missing = required - result.keys()
    if missing:
        raise ValueError(
            f"Judge response missing required fields: {sorted(missing)}"
        )

    result["judge_prompt_version"] = judge_prompt_version
    return result
