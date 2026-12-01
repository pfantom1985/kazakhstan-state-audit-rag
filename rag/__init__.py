"""
Публичный API RAG-помощника.

Каждый вызов rag.answer(...) создаёт отдельную трассировку Langfuse
через rag.langfuse.traced_answer().
"""

from __future__ import annotations

from typing import Any, Dict

from rag.agent import Strategy

__all__ = ["answer"]


def answer(
    question: str,
    strategy: Strategy = "structure_aware",
    top_k: int | None = None,
    language: str | None = None,
) -> Dict[str, Any]:
    """
    Выполняет RAG-запрос. Генерация одна, в rag.agent.answer.

    При настроенном Langfuse spans embed_query, retrieve и generate
    пишутся по уже посчитанному следу.
    """
    # Локальный импорт исключает циклическую зависимость:
    # rag.langfuse -> rag.agent, но не -> rag.
    from rag.langfuse import traced_answer

    return traced_answer(
        question=question,
        strategy=strategy,
        top_k=top_k,
        language=language,
    )
