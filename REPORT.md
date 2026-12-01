# Evaluation

Выбор стратегии сделан по split `dev`. `held_out` в выбор не входил.
Семантическая поддержка цитаты (`citation_support`) проставлена вручную: каждое содержательное утверждение есть в тексте процитированных чанков. Перевод на язык вопроса допустим. `in_scope` без цитат — false. Жёсткий `out_of_scope` отказ без нормы и без цитат — true.
`observed_language` сверен автором по тексту ответа до секции Sources. Детектор с этой разметкой совпал. Отдельный ревьюер, владеющий казахским, эталоны и ответы не проверял.

Выбранная стратегия: `structure_aware`.

| Split | Strategy | Recall | Answer | Citation | Support | Language | Refusal |
|---|---|---:|---:|---:|---:|---:|---:|
| dev | structure_aware | 1.000 | 2.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dev | fixed_size | 0.833 | 1.733 | 0.867 | 0.867 | 1.000 | 1.000 |
| held_out | structure_aware | 1.000 | 1.600 | 1.000 | 1.000 | 1.000 | 1.000 |
| held_out | fixed_size | 1.000 | 2.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Citation support

Без поддержки: Q02/fixed_size, Q12/fixed_size.

## Errors

- dev/fixed_size: errors=[], false_refusals=['Q02', 'Q12']

## Judge scores

Ручная сверка 8 оценок по `prompts/judge.md` от 2026-12-01. Поле `answer_correctness` и таблица выше не пересчитывались.

Совпали: Q01/structure_aware 2, Q07/structure_aware 2, Q09/structure_aware 2, Q16/structure_aware 2.

Расхождения: Q19/structure_aware 0→2, Q02/fixed_size 0→2, Q07/fixed_size 1→0, Q12/fixed_size 1→2.

## Kazakh review

Ревьюера, владеющего казахским, в пакете не было. Эталоны Q06–Q10, Q18 и Q19 написаны в репозитории по русским статьям и `prompts/glossary.md`. Автор сверил язык текста до Sources и термины `үнемділік`, `шынайылық`. Это не подпись носителя.
