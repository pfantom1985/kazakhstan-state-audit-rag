import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from rag.langfuse import traced_answer


QUESTIONS_PATH = PROJECT_DIR / "eval" / "questions.jsonl"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

STRATEGIES = ["structure_aware", "fixed_size"]


def load_questions() -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []

    with QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Некорректный JSON в {QUESTIONS_PATH}, "
                    f"строка {line_number}: {error}"
                ) from error

    return questions


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def calculate_term_coverage(
    answer: str,
    expected_terms: list[str],
) -> tuple[float, list[str]]:
    normalized_answer = normalize(answer)

    matched_terms = [
        term
        for term in expected_terms
        if normalize(term) in normalized_answer
    ]

    coverage = (
        len(matched_terms) / len(expected_terms)
        if expected_terms
        else 0.0
    )

    return round(coverage, 3), matched_terms


def source_summary(sources: list[dict[str, Any]]) -> str:
    source_lines = []

    for source in sources:
        source_lines.append(
            "{document} | {section} | pages {start}-{end} | "
            "distance={distance}".format(
                document=source.get("source", ""),
                section=source.get("section", ""),
                start=source.get("start_page", ""),
                end=source.get("end_page", ""),
                distance=source.get("distance", ""),
            )
        )

    return " || ".join(source_lines)


def run_evaluation() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for strategy in STRATEGIES:
        print(f"\nСтратегия: {strategy}")

        for item in load_questions():
            question_id = item["id"]
            question = item["question"]
            expected_terms = item["expected_terms"]

            print(f"  {question_id}: {question}")

            result = traced_answer(
                question=question,
                strategy=strategy,
            )

            answer = result.get("answer", "")
            sources = result.get("sources", [])

            coverage, matched_terms = calculate_term_coverage(
                answer=answer,
                expected_terms=expected_terms,
            )

            rows.append(
                {
                    "question_id": question_id,
                    "question": question,
                    "strategy": strategy,
                    "term_coverage": coverage,
                    "matched_terms": "; ".join(matched_terms),
                    "expected_terms": "; ".join(expected_terms),
                    "sources_count": len(sources),
                    "sources": source_summary(sources),
                    "answer": answer,
                    "trace_id": result.get("trace_id", ""),
                }
            )

    return rows


def write_csv(rows: list[dict[str, Any]]) -> Path:
    output_path = RESULTS_DIR / "rag_evaluation.csv"

    fieldnames = [
        "question_id",
        "question",
        "strategy",
        "term_coverage",
        "matched_terms",
        "expected_terms",
        "sources_count",
        "sources",
        "answer",
        "trace_id",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def write_report(rows: list[dict[str, Any]]) -> Path:
    output_path = RESULTS_DIR / "rag_evaluation_report.md"

    grouped: dict[str, list[dict[str, Any]]] = {}

    for row in rows:
        grouped.setdefault(row["strategy"], []).append(row)

    lines = [
        "# RAG evaluation report",
        "",
        "## Configuration",
        "",
        "- Strategies: `structure_aware`, `fixed_size`.",
        "- Metric: coverage of expected terms in generated answers.",
        "- Sources: Chroma retrieved chunks.",
        "",
        "## Aggregate results",
        "",
        "| Strategy | Questions | Mean term coverage |",
        "|---|---:|---:|",
    ]

    for strategy, strategy_rows in grouped.items():
        mean_coverage = sum(
            float(row["term_coverage"])
            for row in strategy_rows
        ) / len(strategy_rows)

        lines.append(
            f"| {strategy} | {len(strategy_rows)} | "
            f"{mean_coverage:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Per-question results",
            "",
            "| ID | Strategy | Coverage | Sources | Matched terms |",
            "|---|---|---:|---:|---|",
        ]
    )

    for row in rows:
        lines.append(
            f"| {row['question_id']} | "
            f"{row['strategy']} | "
            f"{row['term_coverage']:.3f} | "
            f"{row['sources_count']} | "
            f"{row['matched_terms']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Term coverage is a lightweight diagnostic metric.",
            "- A high value does not prove legal accuracy or citation quality.",
            "- Review answers, retrieved passages, Chroma distance, and user feedback before choosing a production strategy.",
        ]
    )

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return output_path


def main() -> None:
    rows = run_evaluation()

    csv_path = write_csv(rows)
    report_path = write_report(rows)

    print("\nEvaluation завершён.")
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()