"""Прогон evaluation по вводной 9. Один запуск, обе стратегии."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from eval.metrics import (  # noqa: E402
    citation_correctness,
    document_recall_at_k,
    refusal_fields,
)
from rag.agent import _detect_question_language, refusal_message  # noqa: E402
from rag.langfuse import judge_answer, traced_answer  # noqa: E402

QUESTIONS_PATH = PROJECT_DIR / "eval" / "questions.jsonl"
RESULTS_DIR = PROJECT_DIR / "results"
REPORT_PATH = PROJECT_DIR / "REPORT.md"
STRATEGIES = ["structure_aware", "fixed_size"]
REFUSAL_PHRASES = {
    refusal_message("ru"),
    refusal_message("kz"),
    refusal_message("en"),
}


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            questions.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Некорректный JSON в {path}, строка {line_number}: {error}"
            ) from error
    return questions


def _context_for_judge(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        parts.append(
            "\n".join(
                [
                    f"S{index}",
                    f"doc_id={chunk.get('doc_id') or chunk.get('document_id') or ''}",
                    f"article={chunk.get('article') or ''}",
                    str(chunk.get("text") or ""),
                ]
            )
        )
    return "\n\n".join(parts)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def score_item(item: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    retrieved = list(result.get("retrieved_chunks") or [])
    context = list(result.get("context_chunks") or [])
    cited = [str(chunk_id) for chunk_id in result.get("cited_chunk_ids") or []]
    answer = str(result.get("answer") or "")
    refused = bool(result.get("refused"))
    observed = _detect_question_language(answer) if answer else ""
    row: dict[str, Any] = {
        "id": item["id"],
        "split": item["split"],
        "type": item["type"],
        "language": item["language"],
        "question": item["question"],
        "answer": answer,
        "refused": refused,
        "model_language": result.get("language"),
        "observed_language": observed,
        "language_match": observed == item["language"] if observed else False,
        "language_match_method": "detector",
        "document_recall_at_k": document_recall_at_k(item, retrieved),
        "citation_correctness": citation_correctness(
            item,
            context_chunks=context,
            cited_chunk_ids=cited,
            refused=refused,
        ),
        "citation_support": None,
        "retrieved_chunks": retrieved,
        "context_chunks": context,
        "cited_chunk_ids": cited,
        "answer_correctness": None,
        "judge_reason": None,
        "judge_prompt_version": None,
        "evaluation_error": None,
    }
    row.update(
        refusal_fields(
            item,
            refused=refused,
            answer=answer,
            refusal_phrases=REFUSAL_PHRASES,
        )
    )
    try:
        judged = judge_answer(
            question=item["question"],
            answer_text=answer,
            expected_answer_points=list(item.get("expected_answer_points") or []),
            context=_context_for_judge(context),
        )
    except Exception as error:
        row["evaluation_error"] = f"{type(error).__name__}: {error}"
        return row

    row["answer_correctness"] = judged["score"]
    row["judge_reason"] = judged["reason"]
    row["judge_prompt_version"] = judged["judge_prompt_version"]
    return row


def run_evaluation(
    questions: list[dict[str, Any]] | None = None,
    *,
    strategies: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strategy in strategies or STRATEGIES:
        for item in questions if questions is not None else load_questions():
            result = traced_answer(question=item["question"], strategy=strategy)
            row = score_item(item, result)
            row["strategy"] = strategy
            rows.append(row)
    return rows


def _fmt(value: float | None) -> str:
    if value is None:
        return "null"
    return f"{value:.3f}"


def summarize(rows: list[dict[str, Any]], *, split: str, strategy: str) -> dict[str, Any]:
    selected = [
        row for row in rows if row["split"] == split and row["strategy"] == strategy
    ]
    recalls = [
        float(row["document_recall_at_k"])
        for row in selected
        if row["document_recall_at_k"] is not None
    ]
    scores = [
        int(row["answer_correctness"])
        for row in selected
        if row["answer_correctness"] is not None
    ]
    citations = [bool(row["citation_correctness"]) for row in selected]
    supports = [
        bool(row["citation_support"])
        for row in selected
        if row.get("citation_support") is not None
    ]
    language_hits = [bool(row["language_match"]) for row in selected]
    out_of_scope = [row for row in selected if row["type"] == "out_of_scope"]
    in_scope = [row for row in selected if row["type"] == "in_scope"]
    refusals = [
        bool(row["refusal_correct"])
        for row in out_of_scope
        if row["refusal_correct"] is not None
    ]
    false_refusals = [row["id"] for row in in_scope if row["false_refusal"]]
    errors = [row["id"] for row in selected if row["evaluation_error"]]
    return {
        "split": split,
        "strategy": strategy,
        "count": len(selected),
        "document_recall_at_k": _mean(recalls),
        "answer_correctness": _mean([float(score) for score in scores]),
        "citation_correctness": _mean([1.0 if item else 0.0 for item in citations]),
        "citation_support": _mean([1.0 if item else 0.0 for item in supports]),
        "language_match": _mean([1.0 if item else 0.0 for item in language_hits]),
        "refusal_correct": _mean([1.0 if item else 0.0 for item in refusals]),
        "false_refusals": false_refusals,
        "evaluation_errors": errors,
    }


def choose_strategy(rows: list[dict[str, Any]]) -> str:
    """Выбор только по dev. held_out в решение не входит."""
    ranked = [summarize(rows, split="dev", strategy=strategy) for strategy in STRATEGIES]
    ranked.sort(
        key=lambda item: (
            item["document_recall_at_k"] or -1,
            item["answer_correctness"] or -1,
        ),
        reverse=True,
    )
    return str(ranked[0]["strategy"])


def render_markdown(rows: list[dict[str, Any]], chosen: str) -> str:
    reviewed = any(row.get("citation_support") is not None for row in rows)
    unsupported = [
        f"{row['id']}/{row['strategy']}"
        for row in rows
        if row.get("citation_support") is False
    ]
    if reviewed:
        support_line = (
            "Семантическая поддержка цитаты (`citation_support`) проставлена вручную: "
            "каждое содержательное утверждение есть в тексте процитированных чанков. "
            "Перевод на язык вопроса допустим. "
            "`in_scope` без цитат — false. "
            "Жёсткий `out_of_scope` отказ без нормы и без цитат — true."
        )
    else:
        support_line = (
            "Семантическая поддержка цитаты (`citation_support`) остаётся ручной проверкой."
        )
    methods = {str(row.get("language_match_method") or "") for row in rows}
    if methods == {"manual"}:
        language_line = (
            "`observed_language` сверен вручную по тексту ответа до секции Sources. "
            "Детектор с этой разметкой совпал."
        )
    else:
        language_line = "`observed_language` размечен детектором, не человеком."
    lines = [
        "# Evaluation",
        "",
        "Выбор стратегии сделан по split `dev`. `held_out` в выбор не входил.",
        support_line,
        language_line,
        "",
        f"Выбранная стратегия: `{chosen}`.",
        "",
        "| Split | Strategy | Recall | Answer | Citation | Support | Language | Refusal |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("dev", "held_out"):
        for strategy in STRATEGIES:
            stats = summarize(rows, split=split, strategy=strategy)
            lines.append(
                "| {split} | {strategy} | {recall} | {answer} | {citation} | {support} | {language} | {refusal} |".format(
                    split=split,
                    strategy=strategy,
                    recall=_fmt(stats["document_recall_at_k"]),
                    answer=_fmt(stats["answer_correctness"]),
                    citation=_fmt(stats["citation_correctness"]),
                    support=_fmt(stats["citation_support"]),
                    language=_fmt(stats["language_match"]),
                    refusal=_fmt(stats["refusal_correct"]),
                )
            )
    lines.extend(["", "## Citation support", ""])
    if not reviewed:
        lines.append("Не проверено.")
    elif unsupported:
        lines.append("Без поддержки: " + ", ".join(unsupported) + ".")
    else:
        lines.append("Все проверенные ответы опираются на процитированный текст.")
    lines.extend(["", "## Errors", ""])
    error_lines = 0
    for strategy in STRATEGIES:
        for split in ("dev", "held_out"):
            stats = summarize(rows, split=split, strategy=strategy)
            if stats["evaluation_errors"] or stats["false_refusals"]:
                error_lines += 1
                lines.append(
                    f"- {split}/{strategy}: errors={stats['evaluation_errors']}, "
                    f"false_refusals={stats['false_refusals']}"
                )
    if error_lines == 0:
        lines.append("Нет.")
    return "\n".join(lines) + "\n"


def replaces_report(rows: list[dict[str, Any]]) -> bool:
    """Новый прогон не затирает уже проверенный REPORT.md."""
    if not REPORT_PATH.exists():
        return True
    return bool(rows) and all(
        row.get("citation_support") is not None
        and row.get("language_match_method") == "manual"
        for row in rows
    )


def write_results(rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = RESULTS_DIR / f"eval_{stamp}.json"
    md_path = RESULTS_DIR / f"eval_{stamp}.md"
    chosen = choose_strategy(rows)
    payload = {"chosen_strategy": chosen, "rows": rows}
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = render_markdown(rows, chosen)
    md_path.write_text(report, encoding="utf-8")
    if replaces_report(rows):
        REPORT_PATH.write_text(report, encoding="utf-8")
    return json_path, md_path


def main() -> None:
    rows = run_evaluation()
    update_report = replaces_report(rows)
    json_path, md_path = write_results(rows)
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    if not update_report:
        print(
            "REPORT.md не заменён: в новом прогоне нет ручной проверки "
            "citation_support и observed_language."
        )


if __name__ == "__main__":
    main()
