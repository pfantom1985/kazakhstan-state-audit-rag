# Kazakhstan State Audit RAG

Мультиязычный RAG-помощник по документам государственного аудита и финансового контроля Республики Казахстан.

Проект отвечает только на вопросы, подтверждаемые локальным нормативным корпусом. Он поддерживает русский (RU), английский (EN) и казахский (KZ) языки, показывает использованные документы и корректно отказывает, если в корпусе недостаточно сведений для точного ответа.

## Возможности

- Retrieval по локальному корпусу нормативных документов D1–D5.
- Ответы на RU, EN и KZ; язык ответа соответствует языку вопроса.
- Ссылки на использованные документы и структурные поля источников.
- Две стратегии сегментации: `structure_aware` и `fixed_size`.
- FastAPI API с защитой `X-API-Key`.
- Streamlit чат-интерфейс.
- Langfuse observability для вызовов `rag.answer(...)`.
- Evaluation артефакты, UI-демо на трёх языках и sanitized export трассировок.
- Корректные отказы на out-of-scope вопросы.

## Структура репозитория

```text
.
├── api/                         # FastAPI service
├── data/
│   └── corpus/                  # D1–D5 PDF и *.meta.json
├── docs/
│   ├── demo/                    # UI screenshots: RU, EN, KZ
│   └── langfuse/                # sanitized Langfuse traces
├── eval/                        # comparative evaluation runner and questions
├── prompts/                     # system.md and judge.md
├── rag/                         # retrieval, chunking, embeddings, tracing
├── results/                     # eval_20261201T121059Z.json и .md
├── scripts/                     # source and Chroma-index scripts
├── ui/                          # Streamlit UI
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
├── REPORT.md
├── poetry.lock
├── poetry.toml
└── pyproject.toml
```

## Corpus

В `data/corpus/` лежат PDF преподавателя `D1.pdf`–`D5.pdf`. Это русские тексты по `source_url` из задания. Поле `title` — английское название из задания. Поле `language` — `ru`: так подписан текст файла, не язык вопросов.

30 ноября 2026 английские страницы Adilet проверены отдельно. У D1 есть неофициальный перевод, в корпус он не подставлялся. D2–D5 по `/eng/` не находятся. Замена одна на всю когорту и записана в `data/corpus/manifest.json` и `D{N}.meta.json` (`replacement_record`, `english_check`).

| ID | title | language | english_available |
|---|---|---|---|
| D1 | On State Audit and Financial Control | ru | true |
| D2 | Rules for Conducting External State Audit and Financial Control | ru | false |
| D3 | Rules for Establishing and Maintaining the Unified State Audit Database | ru | false |
| D4 | Procedural Standards for External State Audit | ru | false |
| D5 | On Amending Regulatory Resolution No. 12-НҚ of the Supreme Audit Chamber dated 9 September 2024 | ru | false |

## Пакет p1-support

Файлов `p1-support/` в выдаче не было: `e5_embeddings.py`, `judge.py`, `judge_prompt.txt`, `metrics.py`, `README.md`. Каталог в репозиторий не добавлялся. Роли закрыты своими модулями.

| Файл задания | Чем закрыт |
|---|---|
| `e5_embeddings.py` | `rag/embeddings.py`: префиксы `query:` и `passage:`, `normalize_embeddings=True`, ревизия `d128750597153bb5987e10b1c3493a34e5a4502a` |
| `judge.py` | `rag.langfuse.judge_answer`. Вызов только из `eval/run.py` |
| `judge_prompt.txt` | `prompts/judge.md`, загрузка `judge` / `production` |
| `metrics.py` | `eval/metrics.py`: `document_recall_at_k`, `citation_correctness`, `refusal_fields` |

`answer()`, API и UI `judge_answer` не вызывают.

## Requirements

Для запуска нужны:

- Docker Desktop with Docker Compose v2 — рекомендуемый воспроизводимый путь;
- или Python 3.11+ для локального запуска;
- OpenAI API key для генерации ответов;
- Langfuse keys для трассировок; без них RAG продолжает работать, но `trace_id` будет `null`;
- интернет-доступ при первом запуске для загрузки embedding-модели `intfloat/multilingual-e5-base`, ревизия `d128750597153bb5987e10b1c3493a34e5a4502a`. Это снимок, которым собран локальный индекс. Смена ревизии требует пересборки.

В репозитории нет рабочих ключей, Chroma runtime database, Hugging Face cache или виртуального окружения.

## Configuration

Создайте `.env` на основе шаблона:

```bash
cp .env.example .env
```

Заполните как минимум:

```dotenv
OPENAI_API_KEY=your_openai_api_key
RAG_API_KEY=your_local_api_key
RAG_CLIENT_API_KEY=your_local_api_key

EMBEDDING_MODEL=intfloat/multilingual-e5-base
OPENAI_CHAT_MODEL=gpt-4o-mini
```

Ревизия `intfloat/multilingual-e5-base` зафиксирована в коде: `d128750597153bb5987e10b1c3493a34e5a4502a`. Это единственный локальный снимок Hub, `refs/main` указывает на него. Индекс под эту ревизию уже собран и не пересчитывался.

Для Langfuse observability добавьте:

```dotenv
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

`.env` и любые `.env.*` исключены из Git; в Git допускается только `.env.example`.

Проверка наличия переменных без вывода их значений:

```bash
python - <<'PY'
import os
from dotenv import load_dotenv

load_dotenv()

for key in (
    "OPENAI_API_KEY",
    "RAG_API_KEY",
    "RAG_CLIENT_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
):
    print(f"{key}: {'SET' if os.getenv(key) else 'MISSING'}")
PY
```

## Reproducible Docker launch

Это рекомендуемый путь для чистого клона репозитория.

### 1. Build and start

Из корня репозитория выполните:

```bash
docker compose up --build
```

Compose выполняет следующую последовательность:

```text
data/corpus/*.pdf + *.meta.json
        -> rag-indexer
        -> Chroma named volume
        -> rag-api
        -> rag-ui
```

`rag-indexer` один раз строит обе Chroma-коллекции из корпуса и при следующих запусках их не трогает, если в коллекции уже есть чанки:

- `kazakhstan_state_audit_structure_aware`;
- `kazakhstan_state_audit_fixed`.

Первый запуск может занять больше времени: Docker скачивает зависимости и embedding-модель. В Git не хранятся Chroma SQLite/segment files и Hugging Face cache; они создаются в Docker named volumes.

После успешного запуска:

```text
API: http://127.0.0.1:8000
OpenAPI: http://127.0.0.1:8000/docs
UI: http://127.0.0.1:8501
```

### 2. Stop services

```bash
docker compose down
```

Эта команда останавливает сервисы и сохраняет named volumes. Следующий `docker compose up` поднимает чат по уже записанному индексу и не пересчитывает эмбеддинги.

### 3. Reset runtime data

Используйте эту команду только если нужно полностью удалить Docker runtime index и model cache:

```bash
docker compose down -v
```

После этого следующий `docker compose up --build` заново скачает модель и создаст обе Chroma-коллекции из `data/corpus/`.

### 4. Verify health

```bash
curl -fsS http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

## Local Python launch

Локальный запуск нужен для разработки или диагностики. Все команды выполняются из корня репозитория.

### 1. Create environment and install

Нужен Poetry 2. Он создаёт `.venv` в корне репозитория.

```bash
poetry install
source .venv/bin/activate
```

Для Windows PowerShell:

```powershell
poetry install
.venv\Scripts\Activate.ps1
```

Docker-образы по-прежнему ставят зависимости из `requirements-api.txt` и `requirements-ui.txt`. Локальный запуск идёт через Poetry.

### 2. Build indexes locally

Локальная индексация создаёт `chroma_db/` в рабочей папке; этот runtime-каталог не добавляется в Git.

Команда без флага удаляет коллекцию и строит её заново. Повторный запуск с `--if-missing` оставляет уже записанный индекс.

```bash
python -m rag.index --strategy structure_aware
python -m rag.index --strategy fixed_size
```

Проверьте обе коллекции:

```bash
python - <<'PY'
from rag.agent import load_chroma_collection

for strategy in ("structure_aware", "fixed_size"):
    collection = load_chroma_collection(strategy)
    print(f"{strategy}: {collection.count()} chunks")
PY
```

### 3. Run API and UI

В первом терминале:

```bash
uvicorn api.main:app --reload
```

Во втором терминале:

```bash
streamlit run ui/app.py
```

Адреса локального запуска:

```text
API: http://127.0.0.1:8000
UI: http://127.0.0.1:8501
```

## Public Python API

Публичная функция:

```python
from rag import answer

result = answer(
    "Какова цель государственного аудита?",
    strategy="structure_aware",
    top_k=3,
)

print(result["answer"])
print(result["sources"])
print(result["refused"])
print(result.get("trace_id"))
```

`question` — единственный обязательный аргумент. `strategy` по умолчанию `structure_aware`, `top_k` по умолчанию 3.

Результат содержит:

```text
answer
sources
refused
language
trace_id
retrieved_chunks
context_chunks
cited_chunk_ids
```

`retrieved_chunks`, `context_chunks` и `cited_chunk_ids` заполняет runtime. Текст ответа лежит в `answer`.

`trace_id` может быть `null`, если Langfuse keys не заданы.

## API usage

Protected endpoint:

```text
POST /answer
Header: X-API-Key: <RAG_API_KEY>
```

Example request:

```bash
curl -sS http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $RAG_API_KEY" \
  -d '{
    "question": "Какова цель государственного аудита?",
    "strategy": "structure_aware"
  }'
```

Health endpoint does not require an API key:

```text
GET /health
```

## Chunking strategies

Локальный индекс, без гибридного поиска:

| Strategy | Что делает | Чанков |
|---|---|---:|
| `structure_aware` | Режет по частям, главам и статьям. В метаданных чанка есть `doc_id`, `doc_title`, `source_url`, `article`, `chunk_id` | 634 |
| `fixed_size` | Режет текст на окна фиксированной длины с перекрытием | 545 |

Сравнение от 1 декабря 2026, split `dev`, `top_k = 3`:

| Strategy | Document recall | Answer 0–2 | Citation membership | Refusal |
|---|---:|---:|---:|---:|
| `structure_aware` | 1.000 | 2.000 | 1.000 | 1.000 |
| `fixed_size` | 0.833 | 1.733 | 0.867 | 1.000 |

Стратегия по умолчанию — `structure_aware`. Выбор сделан по `dev`. На этом split у `fixed_size` ложные отказы Q02 и Q12.

## Evaluation

`eval/questions.jsonl` содержит 20 вопросов: 15 `in_scope`, 5 `out_of_scope`, в каждом языке (`ru`, `kz`, `en`) не меньше пяти. Пять вопросов помечены `split: "held_out"`, остальные `dev`.

```bash
python -m eval.run
```

`python -m rag.evaluation` этот прогон не запускает. Один запуск считает обе стратегии и пишет новую пару `results/eval_<timestamp>.json` и `.md`. Уже лежащий `REPORT.md` не заменяется, пока в новом прогоне нет ручной проверки `citation_support` и `observed_language`.

Метрики:

- `document_recall_at_k` по `doc_id` извлечённых чанков. Для `out_of_scope` значение `null`.
- `answer_correctness` — судья 0/1/2, только внутри evaluation. В `results/eval_20261201T121059Z.json` вручную сверены 8 оценок по `prompts/judge.md`. Баллы строк не менялись. Расхождения: Q19/structure_aware 0→2, Q02/fixed_size 0→2, Q07/fixed_size 1→0, Q12/fixed_size 1→2.
- `citation_correctness` — ссылка входит в поданный контекст. Пустой список для содержательного ответа не засчитывается. `citation_support` — ручная проверка, что утверждение есть в тексте процитированного чанка. В `results/eval_20261201T121059Z.json` без поддержки только `Q02/fixed_size` и `Q12/fixed_size`.
- `refusal_correct` — для `out_of_scope` нужен и флаг отказа, и жёсткая фраза. Ложные отказы на `in_scope` пишутся отдельно.
- `language_match` сравнивает язык текста ответа с языком вопроса. В `results/eval_20261201T121059Z.json` текст до секции Sources сверен автором: все 40 совпали с языком вопроса, детектор дал те же коды. Ревьюер, владеющий казахским, эталоны Q06–Q10, Q18 и Q19 не проверял: в пакете его не было.

Последний прогон: `results/eval_20261201T121059Z.json`, на текущем индексе и глоссарии. На `dev` цифры те же, что 30 ноября: `structure_aware` recall 1.000 и answer 2.000, `fixed_size` recall 0.833 и answer 1.733. На `held_out` recall обеих стратегий 1.000. Answer: `structure_aware` 1.600, `fixed_size` 2.000. Этот split в выбор стратегии не входил. В казахских ответах Q07 и Q09 теперь `үнемділік` и `шынайылық`.

## Multilingual UI evidence

The UI was tested on 30 November 2026 with `structure_aware` and the question “What is the purpose of state audit?” plus its Russian and Kazakh equivalents. Each answer matched the question language and cited D1, article 3.

- RU: `docs/demo/ui-ru.png`
- EN: `docs/demo/ui-en.png`
- KZ: `docs/demo/ui-kz.png`

## Langfuse observability

When Langfuse credentials are configured, `rag.langfuse.traced_answer()` creates a root `rag_answer` observation with pipeline observations for:

- `embed_query`;
- `retrieve`;
- `generate`.

The repository includes a sanitized export:

```text
docs/langfuse/final-traces-sanitized.json
```

It contains the 43 root `rag_answer` observations from 30 November 2026, 10:00–12:00 UTC. Question text, answer text, retrieved context, user/session IDs, cost, token usage, and credentials are removed. Execution metadata stays, including `system_prompt_version` and `judge_prompt_version`.

## Final materials

- Final report: `REPORT.md`
- Evaluation results: `results/eval_20261201T121059Z.json`, `results/eval_20261201T121059Z.md`
- UI screenshots: `docs/demo/`
- Sanitized Langfuse traces: `docs/langfuse/final-traces-sanitized.json`

## Сдача

Один монолитный репозиторий, промежуточных этапов нет:

https://github.com/pfantom1985/kazakhstan-state-audit-rag

Срок стоит в карточке задания Moodle. Ссылку в карточку нужно вставить вручную.

## Limitations

- The corpus is limited to documents D1–D5 and is predominantly Russian-language.
- The assistant should refuse questions that lack sufficient evidence in the supplied corpus.
- The project is an information-retrieval assistant and does not replace legal advice or verification against current official publications.
- PDF extraction and corpus updates can affect retrieval quality.
- Evaluation metrics are diagnostic and should be complemented by expert review for production or legal use.
