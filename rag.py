"""Ответы по документации LangChain: Qdrant → JEV → агент."""

import argparse
import asyncio
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from qdrant_client import AsyncQdrantClient
from typesafe_sdk import AsyncTypeSafeClient, Noul

load_dotenv()

CHAT_MODEL = "deepseek-v4.1-flash-1017"
EMBEDDING_MODEL = "embeddinggemma-300m"
QDRANT_URL = "http://localhost:6333"
SYSTEM = (
    "Ты отвечаешь на вопросы по документации LangChain. "
    "Перед ответом вызови инструмент поиска. Используй только найденные фрагменты. "
    "Если в них нет ответа, так и скажи. Отвечай на английском."
)


class RAG:
    def __init__(
        self, url: str, collection_name: str, top_k: int = 50, rerank_k: int = 10
    ):
        if not 0 < rerank_k <= top_k:
            raise ValueError("Ожидается 0 < rerank_k <= top_k")
        self.url = url
        self.collection_name = collection_name
        self.top_k = top_k
        self.rerank_k = rerank_k
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=os.getenv("OPENAI_API_KEY_EMBEDDING"),
            base_url=os.getenv("BASE_URL"),
            check_embedding_ctx_length=False,
            chunk_size=16,
            timeout=60,
        )
        self.llm = ChatOpenAI(
            model=CHAT_MODEL,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("BASE_URL"),
            timeout=120,
            max_retries=3,
            extra_body={"reasoning_effort": "none"},
        )

        self.jev_client = AsyncTypeSafeClient(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("BASE_URL"),
            model="typesafe/jev-1.14",
        )

    async def rerank(
        self, docs: list[Document], query: str, batch_size: int = 10
    ) -> list[Document]:
        """Оценка JEV отфильтровывает слабые совпадения после векторного поиска."""
        semaphore = asyncio.Semaphore(2)

        async def process_batch(batch: list[Document]):
            state = {
                "query": query,
                "documents": [
                    {
                        "id": f"doc_{i}",
                        "content": doc.page_content
                    }
                    for i, doc in enumerate(batch)
                ]
            }

            questions = {
                f"doc_{i}": Noul(
                    instructions=(
                        f"Оцени только документ doc_{i} "
                        "из переданного списка. "
                        "Насколько он содержит прямые сведения "
                        "для ответа на query? "
                        "Оцени вероятность релевантности от 0 до 1."
                    )
                )
                for i in range(len(batch))
            }

            async with semaphore:
                resp = await self.jev_client.system_one(state=state, questions=questions)
            return [
                (doc, resp.nouls[f"doc_{i}"].noul)
                for i, doc in enumerate(batch)
            ]

        batches = [docs[i:i + batch_size] for i in range(0, len(docs), batch_size)]
        results = await asyncio.gather(*(process_batch(batch) for batch in batches))
        scored_docs = [item for batch_result in results for item in batch_result]
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_docs if score >= 0.7][:self.rerank_k]

    @traceable(name="rag_query", run_type="chain")
    async def retrieve(self, question: str) -> tuple[str, list[dict]]:
        """Search LangChain documentation for passages that answer the question."""
        client = AsyncQdrantClient(url=self.url, timeout=15)
        try:
            vector = await self.embeddings.aembed_query(question)
            response = await client.query_points(
                collection_name=self.collection_name,
                query=vector,
                with_payload=True,
                limit=self.top_k,
            )
            points = response.points
        finally:
            await client.close()

        documents = [
            Document(
                page_content="".join(p.payload.get("page_content", "")),
                metadata={"source": p.payload.get("source", ""), "score": p.score},
            )
            for p in points
        ]
        documents = await self.rerank(documents, question)
        context = "\n\n".join(
            f"[{i}] source={doc.metadata['source']}\n{doc.page_content}"
            for i, doc in enumerate(documents, start=1)
        )
        return f"Вопрос: {question}\n\nФрагменты:\n{context}", [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in documents
        ]

    async def agent(self, question: str) -> dict:
        run = get_current_run_tree()
        retriever = tool(self.retrieve, response_format="content_and_artifact")
        graph = create_agent(model=self.llm, tools=[retriever], system_prompt=SYSTEM)
        inputs = {"messages": [{"role": "user", "content": question}]}
        result = await graph.ainvoke(inputs)

        # Артефакты принадлежат конкретному запуску, даже если вопросы идут параллельно.
        messages = result["messages"]
        documents = [
            doc
            for message in messages
            if isinstance(message, ToolMessage) and message.name == retriever.name
            for doc in (message.artifact or [])
        ]
        return {
            "answer": messages[-1].text,
            "retrieved_documents": documents,
            "run_id": str(run.id) if run is not None else None,
        }


# Старые ноутбуки импортировали класс под этим именем.
RetrivedArgumentGeneration = RAG


async def main(question: str):
    rag = RAG(QDRANT_URL, os.environ["COLECTION_NAME"])
    try:
        result = await rag.agent(question)
    finally:
        await rag.jev_client.aclose()

    print(result["answer"])
    sources = dict.fromkeys(d["metadata"]["source"] for d in result["retrieved_documents"])
    for source in sources:
        if source:
            print(f"- {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "question", nargs="?", default="How does create_agent function as a harness in LangChain?"
    )
    args = parser.parse_args()
    asyncio.run(main(args.question))
