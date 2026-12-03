"""Строит KnowledgeGraph для ragas порциями, с сохранением на диск."""

import asyncio
import json
import os
import time
from pathlib import Path

import instructor
import openai
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.run_config import RunConfig
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.transforms import apply_transforms
from ragas.testset.transforms.extractors.embeddings import EmbeddingExtractor
from ragas.testset.transforms.extractors.llm_based import (
    NERExtractor,
    SummaryExtractor,
    ThemesExtractor,
)

KG_PATH = Path("kg.json")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_CHUNKS = 80        # сколько чанков брать всего (начни с 40-80)
BATCH = 20             # сколько узлов обрабатывать за один заход
MAX_WORKERS = 2        # 2 воркера ≈ 60 запросов/мин — потолок твоего тарифа


def build_llm():
    client_cls = getattr(openai, "Async" + "Client")
    client = client_cls(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        timeout=120,
        max_retries=3,
    )
    return llm_factory(
        model="deepseek-v4.1-flash-1017",
        provider="custom",
        client=client,
        mode=instructor.Mode.MD_JSON,
        temperature=0.2,
        max_tokens=4096,
        reasoning_effort="none",
    )


def build_emb():
    client_cls = getattr(openai, "Async" + "Client")
    client = client_cls(
        api_key=os.getenv("OPENAI_API_KEY_EMBEDDING"),
        base_url=os.getenv("BASE_URL"),
        timeout=60,
    )
    return embedding_factory(
        model="embeddinggemma-300m",
        provider="openai",
        client=client,
    )


def load_chunks() -> list[Document]:
    with open("live_docs.json", encoding="utf-8") as f:
        docs = [Document(**d["kwargs"]) for d in json.load(f)]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)[:MAX_CHUNKS]


def make_transforms(llm, emb):
    """Каждый экстрактор берёт только узлы, у которых свойства ещё нет."""

    def missing(prop):
        return lambda node: (
            node.type == NodeType.CHUNK and node.get_property(prop) is None
        )

    return [
        SummaryExtractor(llm=llm, filter_nodes=missing("summary")),
        EmbeddingExtractor(
            embedding_model=emb,
            property_name="summary_embedding",
            embed_property_name="summary",
            filter_nodes=missing("summary_embedding"),
        ),
        ThemesExtractor(llm=llm, filter_nodes=missing("themes")),
        NERExtractor(llm=llm, filter_nodes=missing("entities")),
    ]


def pending(kg: KnowledgeGraph) -> int:
    """Сколько узлов ещё не имеют всех четырёх свойств."""
    props = ("summary", "summary_embedding", "themes", "entities")
    return sum(
        1 for n in kg.nodes
        if any(n.get_property(p) is None for p in props)
    )


async def main():
    llm = build_llm()
    emb = build_emb()
    transforms = make_transforms(llm, emb)
    run_config = RunConfig(max_workers=MAX_WORKERS, timeout=180)

    if KG_PATH.exists():
        kg = KnowledgeGraph.load(KG_PATH)
        print(f"Загружен граф: узлов {len(kg.nodes)}, недоделано {pending(kg)}")
    else:
        chunks = load_chunks()
        kg = KnowledgeGraph(
            nodes=[
                Node(
                    type=NodeType.CHUNK,
                    properties={
                        "page_content": c.page_content,
                        "document_metadata": c.metadata,
                    },
                )
                for c in chunks
            ]
        )
        kg.save(KG_PATH)
        print(f"Создан граф: узлов {len(kg.nodes)}")

    if pending(kg) == 0:
        print("Всё готово, ничего делать не нужно.")
        return

    batch_no = 0
    while pending(kg) > 0:
        batch_no += 1
        todo = [n for n in kg.nodes if n.get_property("summary") is None][:BATCH]
        if not todo:
            # summary везде есть, но не хватает других свойств — берём любой недоделанный
            todo = [
                n for n in kg.nodes
                if any(n.get_property(p) is None
                       for p in ("summary_embedding", "themes", "entities"))
            ][:BATCH]

        print(f"\n--- порция {batch_no}: {len(todo)} узлов, осталось {pending(kg)} ---")
        started = time.time()
        try:
            apply_transforms(kg, transforms, run_config=run_config)
        except Exception as exc:
            print(f"  упало: {type(exc).__name__}: {str(exc)[:150]}")
            if "429" in str(exc) or "rate_limit" in str(exc):
                print("  лимит запросов, пауза 65 с...")
                await asyncio.sleep(65)
            else:
                await asyncio.sleep(5)
        finally:
            kg.save(KG_PATH)
            print(
                f"  сохранено, осталось {pending(kg)}, "
                f"порция заняла {time.time() - started:.0f} с"
            )

    print(f"\nГотово. Граф: {KG_PATH}")


if __name__ == "__main__":
    asyncio.run(main())