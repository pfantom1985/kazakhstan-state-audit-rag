# Evaluation

Выбор стратегии сделан по split `dev`. `held_out` в выбор не входил.
Семантическая поддержка цитаты (`citation_support`) проставлена вручную: каждое содержательное утверждение есть в тексте процитированных чанков. Перевод на язык вопроса допустим. `in_scope` без цитат — false. Жёсткий `out_of_scope` отказ без нормы и без цитат — true.
`observed_language` сверен вручную по тексту ответа до секции Sources. Детектор с этой разметкой совпал.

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
