# LangRAG pet — RAG по документации LangChain

Учебный pet-проект: полный конвейер RAG «с нуля до метрик» — от скачивания
документации LangChain до оценки качества ответов метриками RAGAS.

## Что внутри

- **Загрузка и очистка документации** — страницы `docs.langchain.com` качаются
  как markdown, чистятся от разметки и кэшируются в `live_docs.json`.
- **Индексация** — чанкинг, эмбеддинги через OpenAI-совместимый эндпоинт и
  запись в локальный Qdrant (768 измерений, `Distance.DOT`).
- **Agentic RAG** — агент `create_agent` с retrieval-инструментом и реранкером
  FlashRank поверх векторного поиска.
- **Синтетический golden set** — RAGAS `KnowledgeGraph` + `TestsetGenerator`,
  граф строится порциями и сохраняется на диск (возобновляемый прогон).
- **Оценка качества** — шесть метрик RAGAS, логирование прогонов в LangSmith
  и MLflow.

## Стек

`uv` · `langchain` / `langchain-openai` · `qdrant-client` · `ragas` ·
`langsmith` · `mlflow` · `flashrank` · `pandas`

Модели: генерация и judge — `deepseek-v4.1-flash-1017`,
эмбеддинги — `embeddinggemma-300m` (768 измерений).

## Установка

```bash
uv sync
```

Локальный Qdrant:

```bash
docker run -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

Создайте `.env` (в репозиторий он не попадает):

```dotenv
OPENAI_API_KEY=
OPENAI_API_KEY_EMBEDDING=
BASE_URL=
EMBEDDING_MODEL=embeddinggemma-300m
BASE_MODEL=deepseek-v4.1-flash-1017
COLECTION_NAME=langchain_docs

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=lang-rag-pet
```

## Запуск

```bash
uv run processing_docs.py     # скачать и очистить документацию -> live_docs.json
uv run vector_db.py           # чанкинг + эмбеддинги + запись в Qdrant
uv run generate_golden_set.py # построить граф и сгенерировать golden set
uv run run_eval.py            # прогнать оценку и залогировать её в LangSmith
uv run rag.py                 # пример запроса к агенту
```

## Структура

| Файл | Назначение |
|---|---|
| `models.py` | общие экземпляры LLM и эмбеддингов |
| `processing_docs.py` | загрузка, очистка и кэширование документации |
| `vector_db.py` | чанкинг и индексация в Qdrant |
| `rag.py` | ретривер + реранкер + агент |
| `generate_golden_set.py` | синтетический датасет через RAGAS KnowledgeGraph |
| `run_eval.py` | оценка в LangSmith (6 метрик RAGAS) |
| `evalution.py` | альтернативный прогон оценки через RAGAS `experiment` + MLflow |
| `testset*.csv` | версии golden set |
| `test.ipynb` | анализ результатов |

## Метрики

Один из прогонов на `testset.csv` (top-k = 10):

| Метрика | Значение |
|---|---|
| context_recall | 0.75 |
| context_precision | 0.50 |
| context_entity_recall | 0.43 |

Полный набор (faithfulness, answer_relevancy, answer_correctness) считается
в `run_eval.py` и логируется в LangSmith.

## Замечания

- `.env`, `.venv`, `qdrant_storage/` и артефакты MLflow в репозиторий не
  коммитятся.
- Проект учебный: история коммитов — это дневник инженерных решений и откатов.
