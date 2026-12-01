"""Старые метрики для юнит-тестов. Сдача запускается через python -m eval.run."""

import json
import re
from typing import Any

from rag.agent import answer
from rag.langfuse import traced_answer


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, strip extra spaces."""
    return " ".join(text.lower().split())


def _extract_keywords(text: str) -> set[str]:
    """
    Extract keywords from text: split on non-alphanumeric, keep words 3+ chars.
    """
    words = re.findall(
        r"[a-zа-яёқңғәөүұһі0-9]+",
        text.lower(),
        re.IGNORECASE,
    )
    return {w for w in words if len(w) >= 3}


def _answer_points_overlap(answer: str, expected_points: list[str]) -> float:
    """
    Answer relevancy: fraction of expected points covered by the answer.

    A point is covered if at least one keyword from the point appears in the answer.
    """
    if not expected_points:
        return 0.0

    answer_keywords = _extract_keywords(answer)

    covered = 0
    for point in expected_points:
        point_keywords = _extract_keywords(point)
        if not point_keywords:
            continue

        if answer_keywords.intersection(point_keywords):
            covered += 1

    return covered / len(expected_points)


def _sources_used_by_ids(sources: list[dict], used_source_ids: list[str]) -> list[dict]:
    """
    Map used_source_ids (e.g. ['S2']) to actual source objects.

    Convention: S1 -> index 0, S2 -> index 1, etc.
    """
    used = []
    for sid in used_source_ids:
        if not sid.startswith("S"):
            continue
        try:
            idx = int(sid[1:]) - 1
        except ValueError:
            continue
        if 0 <= idx < len(sources):
            used.append(sources[idx])
    return used


def _resolve_result(
    question: str,
    strategy: str,
    top_k: int | None,
    result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Возвращает переданный result либо один вызов traced_answer()."""
    if result is not None:
        return result
    return traced_answer(question, strategy=strategy, top_k=top_k)


def context_recall(
    question: str,
    expected_sources: list[dict[str, Any]],
    strategy: str = "structure_aware",
    top_k: int | None = None,
    *,
    result: dict[str, Any] | None = None,
) -> float:
    """
    Context recall: fraction of expected sources that appear in retrieved context.

    Returns 1.0 if no expected sources (out-of-scope by design).
    Если передан result, повторной генерации нет.
    """
    if not expected_sources:
        return 1.0

    result = _resolve_result(question, strategy, top_k, result)
    used_ids = result.get("used_source_ids", [])
    sources = result.get("sources", [])

    used_sources = _sources_used_by_ids(sources, used_ids)

    if not used_sources:
        return 0.0

    recalled = 0
    for exp in expected_sources:
        exp_doc = exp.get("document_id")
        exp_article = exp.get("article")

        for src in used_sources:
            src_doc = src.get("document_id")
            src_article = src.get("article", "")
            src_articles = set(
                part.strip()
                for part in src.get("articles", "").split(",")
                if part.strip()
            )

            if src_doc == exp_doc and (
                src_article == exp_article or exp_article in src_articles
            ):
                recalled += 1
                break

    return recalled / len(expected_sources)


def context_precision(
    question: str,
    expected_sources: list[dict[str, Any]],
    strategy: str = "structure_aware",
    top_k: int | None = None,
    *,
    result: dict[str, Any] | None = None,
) -> float:
    """
    Context precision: fraction of retrieved sources that are relevant.

    Returns 1.0 if no sources retrieved and no expected sources.
    Если передан result, повторной генерации нет.
    """
    result = _resolve_result(question, strategy, top_k, result)
    used_ids = result.get("used_source_ids", [])
    sources = result.get("sources", [])

    used_sources = _sources_used_by_ids(sources, used_ids)

    if not used_sources:
        return 1.0 if not expected_sources else 0.0

    relevant = 0
    for src in used_sources:
        src_doc = src.get("document_id")
        src_article = src.get("article", "")
        src_articles = set(
            part.strip()
            for part in src.get("articles", "").split(",")
            if part.strip()
        )

        for exp in expected_sources:
            exp_doc = exp.get("document_id")
            exp_article = exp.get("article")

            if src_doc == exp_doc and (
                src_article == exp_article or exp_article in src_articles
            ):
                relevant += 1
                break

    return relevant / len(used_sources)


def answer_relevancy(
    question: str,
    expected_answer_points: list[str],
    strategy: str = "structure_aware",
    top_k: int | None = None,
    *,
    result: dict[str, Any] | None = None,
) -> float:
    """
    Answer relevancy: fraction of expected answer points covered by the answer.
    Если передан result, повторной генерации нет.
    """
    result = _resolve_result(question, strategy, top_k, result)

    if result.get("refused"):
        return 0.0

    answer = result.get("answer", "")
    return _answer_points_overlap(answer, expected_answer_points)


def faithfulness(
    question: str,
    expected_sources: list[dict[str, Any]],
    strategy: str = "structure_aware",
    top_k: int | None = None,
    *,
    result: dict[str, Any] | None = None,
) -> float:
    """
    Faithfulness: whether all claims in the answer are supported by retrieved sources.

    Simplified heuristic: if answer is non-empty and at least one expected source
    is in used sources, return 1.0; else 0.0.
    Если передан result, повторной генерации нет.
    """
    result = _resolve_result(question, strategy, top_k, result)

    if result.get("refused"):
        return 1.0  # refused answers are considered safe

    if not result.get("answer"):
        return 0.0

    used_ids = result.get("used_source_ids", [])
    sources = result.get("sources", [])
    used_sources = _sources_used_by_ids(sources, used_ids)

    if not expected_sources:
        # Out-of-scope: faithfulness is 1.0 if answer indicates out-of-scope
        answer_norm = _normalize_text(result.get("answer", ""))
        if "out of scope" in answer_norm or "вне области" in answer_norm or "ауқымнан тыс" in answer_norm:
            return 1.0
        return 0.5  # uncertain

    if not used_sources:
        return 0.0

    # Simplified: assume faithful if at least one expected source is used
    for exp in expected_sources:
        exp_doc = exp.get("document_id")
        exp_article = exp.get("article")

        for src in used_sources:
            src_doc = src.get("document_id")
            src_article = src.get("article", "")
            src_articles = set(
                part.strip()
                for part in src.get("articles", "").split(",")
                if part.strip()
            )

            if src_doc == exp_doc and (
                src_article == exp_article or exp_article in src_articles
            ):
                return 1.0

    return 0.5


def run_evaluation(
    dataset_path: str = "evaluation_dataset.json",
    strategy: str = "structure_aware",
    top_k: int | None = None,
) -> dict[str, Any]:
    """
    Run evaluation on the dataset and return aggregated metrics.

    Один answer() на пункт. context_recall, context_precision,
    answer_relevancy и faithfulness считаются из этого результата
    и сами traced_answer() не вызывают.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    in_scope = dataset.get("in_scope", [])
    out_of_scope = dataset.get("out_of_scope", [])

    metrics = {
        "context_recall": [],
        "context_precision": [],
        "answer_relevancy": [],
        "faithfulness": [],
    }

    for item in in_scope + out_of_scope:
        question = item["question"]
        expected_points = item.get("expected_answer_points", [])
        expected_sources = item.get("expected_sources", [])

        result = answer(question=question, strategy=strategy, top_k=top_k)
        recall = context_recall(
            question,
            expected_sources,
            strategy,
            top_k,
            result=result,
        )
        precision = context_precision(
            question,
            expected_sources,
            strategy,
            top_k,
            result=result,
        )
        relevancy = answer_relevancy(
            question,
            expected_points,
            strategy,
            top_k,
            result=result,
        )
        faith = faithfulness(
            question,
            expected_sources,
            strategy,
            top_k,
            result=result,
        )

        metrics["context_recall"].append(recall)
        metrics["context_precision"].append(precision)
        metrics["answer_relevancy"].append(relevancy)
        metrics["faithfulness"].append(faith)

    def avg(values: list[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    return {
        "context_recall": avg(metrics["context_recall"]),
        "context_precision": avg(metrics["context_precision"]),
        "answer_relevancy": avg(metrics["answer_relevancy"]),
        "faithfulness": avg(metrics["faithfulness"]),
        "per_metric": metrics,
    }


def main() -> None:
    """Не гоняет evaluation_dataset.json. Сдача — python -m eval.run."""
    raise SystemExit(
        "Сдача считает eval/questions.jsonl через python -m eval.run. "
        "python -m rag.evaluation по evaluation_dataset.json не запускается."
    )


if __name__ == "__main__":
    main()
