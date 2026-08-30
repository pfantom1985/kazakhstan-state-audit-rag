# RAG evaluation report

## Configuration

- Strategies: `structure_aware`, `fixed_size`.
- Metric: coverage of expected terms in generated answers.
- Sources: Chroma retrieved chunks.

## Aggregate results

| Strategy | Questions | Mean term coverage |
|---|---:|---:|
| structure_aware | 8 | 0.656 |
| fixed_size | 8 | 0.365 |

## Per-question results

| ID | Strategy | Coverage | Sources | Matched terms |
|---|---|---:|---:|---|
| Q01 | structure_aware | 0.750 | 5 | анализ; оценка; проверка |
| Q02 | structure_aware | 1.000 | 5 | внешний; внутренний |
| Q03 | structure_aware | 1.000 | 5 | аудит финансовой отчетности; аудит эффективности; аудит соответствия |
| Q04 | structure_aware | 1.000 | 5 | конечных результатов; достоверности; внутренних процессов; сохранности активов |
| Q05 | structure_aware | 0.250 | 5 | эффективности |
| Q06 | structure_aware | 0.000 | 5 |  |
| Q07 | structure_aware | 1.000 | 5 | соблюдения; законодательства; актов |
| Q08 | structure_aware | 0.250 | 5 | честности |
| Q01 | fixed_size | 0.500 | 5 | оценка; проверка |
| Q02 | fixed_size | 0.000 | 5 |  |
| Q03 | fixed_size | 1.000 | 5 | аудит финансовой отчетности; аудит эффективности; аудит соответствия |
| Q04 | fixed_size | 0.000 | 5 |  |
| Q05 | fixed_size | 0.250 | 5 | эффективности |
| Q06 | fixed_size | 0.250 | 5 | обоснованности |
| Q07 | fixed_size | 0.667 | 5 | законодательства; актов |
| Q08 | fixed_size | 0.250 | 5 | честности |

## Interpretation

- Term coverage is a lightweight diagnostic metric.
- A high value does not prove legal accuracy or citation quality.
- Review answers, retrieved passages, Chroma distance, and user feedback before choosing a production strategy.