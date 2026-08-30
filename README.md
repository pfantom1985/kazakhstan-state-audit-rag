# Kazakhstan State Audit RAG

Мультиязычный RAG-помощник по документам государственного аудита и финансового контроля Республики Казахстан.

Проект отвечает только на вопросы, подтверждаемые локальным нормативным корпусом. Он поддерживает русский (RU), английский (EN) и казахский (KK) языки, показывает использованные документы и корректно отказывает, если в корпусе недостаточно сведений для точного ответа.

## Возможности

- Retrieval по локальному корпусу нормативных документов D1–D5.
- Ответы на RU, EN и KK; язык ответа соответствует языку вопроса.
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
│   ├── demo/                    # UI screenshots: RU, EN, KK
│   └── langfuse/                # sanitized Langfuse traces
├── eval/                        # comparative evaluation runner and questions
├── prompts/                     # system.md and judge.md
├── rag/                         # retrieval, chunking, embeddings, tracing
├── results/                     # evaluation CSV and report
├── scripts/                     # source and Chroma-index scripts
├── ui/                          # Streamlit UI
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
├── REPORT.md
└── pyproject.toml
```

## Requirements

Для запуска нужны:

- Docker Desktop with Docker Compose v2 — рекомендуемый воспроизводимый путь;
- или Python 3.11+ для локального запуска;
- OpenAI API key для генерации ответов;
- Langfuse keys для трассировок; без них RAG продолжает работать, но `trace_id` будет `null`;
- интернет-доступ при первом запуске для загрузки embedding-модели `intfloat/multilingual-e5-base`.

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

`rag-indexer` строит обе Chroma-коллекции из корпуса:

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

Эта команда останавливает сервисы и сохраняет named volumes. Следующий запуск использует существующие volumes; `rag-indexer` пересобирает коллекции из корпуса.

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

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .[dev]
pip install -r requirements-api.txt
pip install -r requirements-ui.txt
```

Для Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
pip install -r requirements-api.txt
pip install -r requirements-ui.txt
```

### 2. Build indexes locally

Локальная индексация создаёт `chroma_db/` в рабочей папке; этот runtime-каталог не добавляется в Git.

```bash
python -m scripts.build_index --strategy structure_aware
python -m scripts.build_index --strategy fixed_size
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

`question` — единственный обязательный аргумент. `strategy` и `top_k` имеют значения по умолчанию.

Результат содержит:

```text
answer
sources
refused
language
trace_id
```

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

| Strategy | Description | Isolated Docker chunks | Mean term coverage |
|---|---|---:|---:|
| `structure_aware` | Splits around document parts, chapters, and articles; retains legal context in chunk metadata | 299 | 0.656 |
| `fixed_size` | Splits normalized text into fixed-size overlapping character windows | 266 | 0.365 |

The comparison uses `eval/questions.jsonl` and `eval/run.py`. The retained results are available in:

```text
results/rag_evaluation.csv
results/rag_evaluation_report.md
```

`structure_aware` is the default strategy because it performed better on the retained diagnostic metric.

## Evaluation

Run the comparative evaluation:

```bash
python -m eval.run
```

It evaluates both chunking strategies for the eight in-scope questions in `eval/questions.jsonl` and writes:

```text
results/rag_evaluation.csv
results/rag_evaluation_report.md
```

The metric is expected-term coverage in generated answers. It is diagnostic only and does not by itself prove legal accuracy, completeness, citation quality, or fitness for legal advice.

`rag/evaluation.py` additionally exposes heuristic metrics over `evaluation_dataset.json`, which includes in-scope and five out-of-scope examples:

```bash
python -m rag.evaluation
```

The final isolated API verification tested all five out-of-scope examples: all returned `refused=True` and no sources.

## Multilingual UI evidence

The UI was tested with `structure_aware` using the question “What is the purpose of state audit?” and its RU/KK equivalents. Each test returned a language-matched answer and source D1.

- RU: `docs/demo/ui-ru.png`
- EN: `docs/demo/ui-en.png`
- KK: `docs/demo/ui-kk.png`

## Langfuse observability

When Langfuse credentials are configured, `rag.langfuse.traced_answer()` creates a root `rag_answer` observation with pipeline observations for:

- `embed_query`;
- `retrieve`;
- `generate`.

The repository includes a sanitized export:

```text
docs/langfuse/final-traces-sanitized.json
```

It contains 25 anonymized root observations and execution metadata without question text, answer text, retrieved context, user/session IDs, cost data, token usage, or credentials.

## Final materials

- Final report: `REPORT.md`
- Evaluation results: `results/`
- UI screenshots: `docs/demo/`
- Sanitized Langfuse traces: `docs/langfuse/final-traces-sanitized.json`

## Limitations

- The corpus is limited to documents D1–D5 and is predominantly Russian-language.
- The assistant should refuse questions that lack sufficient evidence in the supplied corpus.
- The project is an information-retrieval assistant and does not replace legal advice or verification against current official publications.
- PDF extraction and corpus updates can affect retrieval quality.
- Evaluation metrics are diagnostic and should be complemented by expert review for production or legal use.
