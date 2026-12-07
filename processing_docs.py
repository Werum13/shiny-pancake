import json
import os
from pathlib import Path

import requests
from langchain_core.documents import Document

import logging
import re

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

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Prossesing_docs:

    def __init__(self) -> None:
        pass


    def clean_text(self, text: str) -> str:
        if not text:
            return ""

        # 1. Сначала markdown-ссылки: [текст](url) -> текст
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

        # 2. HTML-теги и сущности
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'&[a-zA-Z]+;|&#\d+;', ' ', text)

        # 3. URL и email
        text = re.sub(r'\b(?:https?://|ftp://|www\.)\S+', ' ', text, flags=re.I)
        text = re.sub(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b', ' ', text)

        # 4. Служебные пометки в скобках
        text = re.sub(
            r'[\[\(]\s*(?:фото|видео|источник[^\]\)]*|реклама|'
            r'подробнее[^\]\)]*|читать[^\]\)]*|см\.?\s*также[^\]\)]*|\d+)\s*[\]\)]',
            ' ', text, flags=re.I
        )

        # 5. Служебные фразы (RU + EN)
        for pattern in (
            r'подписывайтесь[^.!?]*[.!?]?',
            r'читайте\s+также[^.!?]*[.!?]?',
            r'смотрите\s+также[^.!?]*[.!?]?',
            r'read\s+more[^.!?]*[.!?]?',
            r'see\s+also[^.!?]*[.!?]?',
            r'источник[:\s][^.!?\n]*',
            r'©[^\n]*',
            r'all\s+rights\s+reserved[^\n]*',
            r'все\s+права\s+защищены[^\n]*',
        ):
            text = re.sub(pattern, ' ', text, flags=re.I)

        # 6. Нормализация пробелов
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r' *\n *', '\n', text)
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()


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
            logger.info(f"Документы сохранены: {len(all_docs)} шт. \nДобавлено: {len(docs)} шт. -> {path}")
        except Exception as e:
            tmp.unlink(missing_ok=True)
            logger.info(f"Не удалось сохранить документы: {type(e).__name__}: {e}")


    def load_docs(self, path: Path = DOCS_PATH) -> list[Document]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.info(f"Кэша нет ({type(e).__name__}), качаем заново.")
            return []
        return [Document(**d["kwargs"]) for d in data] 
    

    def get_documents(self) -> list[Document]: 

        docs: list[Document] = []

        processed_path = self.load_docs()

        cached = [p.metadata['source'][len(DOCS_BASE)+1:] for p in processed_path]

        missing = [d for d in DOC_PATHS if d not in cached]

        for path in missing:

            url = f'{DOCS_BASE}/{path}.md'
            

            try:
                response = requests.get(url=url, timeout=20)
                response.raise_for_status()

            except requests.RequestException as e:
                logger.info(f'Skipping {url}, error: {e}')
                continue

            text = self.clean_text(response.text)

            docs.append(Document(page_content=text, metadata={'source': f'{DOCS_BASE}/{path}'}))

        return docs
    
if __name__ == '__main__':
    parser = Prossesing_docs()
    docs = parser.get_documents()
    parser.save_docs(docs=docs)
