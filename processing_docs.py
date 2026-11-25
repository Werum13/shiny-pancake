import json
import os
from pathlib import Path

import requests
from langchain_core.documents import Document

DOCS_PATH = Path("live_docs.json")

DOCS_BASE = "https://docs.langchain.com"
DOC_PATHS = [
    "oss/python/langchain/agents",
    "oss/python/deepagents/rag",
    "oss/python/langchain/tools",
    "oss/python/langchain/models",
    "oss/python/deepagents/retrieval",
    "oss/python/langchain/knowledge-base",
    "oss/python/langchain/middleware",
    "oss/python/deepagents/overview",
    "oss/python/deepagents/subagents",
    "oss/python/deepagents/streaming",
    "oss/python/deepagents/frontend/subagent-streaming",
    "oss/python/deepagents/backends",
    "oss/python/langgraph/overview",
    'oss/python/langgraph/quickstart',

]

class Prossesing_docs:

    def __init__(self) -> None:
        pass

    def save_docs(self, docs: list[Document], path: Path = DOCS_PATH) -> None:
        """Записать полный набор документов на диск — атомарно."""
        if not docs:
            print("Нечего сохранять: пустой список, файл не тронут.")
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")

        all_docs = self.load_docs() + docs

        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump([d.to_json() for d in all_docs], f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            print(f"Документы сохранены: {len(all_docs)} шт. \nДобавлено: {len(docs)} шт. -> {path}")
        except Exception as e:
            tmp.unlink(missing_ok=True)
            print(f"Не удалось сохранить документы: {type(e).__name__}: {e}")


    def load_docs(self, path: Path = DOCS_PATH) -> list[Document]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Кэша нет ({type(e).__name__}), качаем заново.")
            return []
        return [Document(**d["kwargs"]) for d in data] 
    

    def get_documents(self) -> list[Document]: 

        docs: list[Document] = []

        processed_path = self.load_docs()

        print('—' * 50)

        cached = [p.metadata['source'][len(DOCS_BASE)+1:] for p in processed_path]
        print(cached)

        print('—' * 50)

        missing = [d for d in DOC_PATHS if d not in cached]

        print(missing)

        for path in missing:

            url = f'{DOCS_BASE}/{path}.md'
            

            try:
                response = requests.get(url=url, timeout=20)
                response.raise_for_status()

            except requests.RequestException as e:
                print(f'Skipping {url}, error: {e}')
                continue

            docs.append(Document(page_content=response.text, metadata={'source': f'{DOCS_BASE}/{path}'}))

        return docs