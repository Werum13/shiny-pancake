import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from qdrant_client import AsyncQdrantClient

load_dotenv()

collection_name = "langchain_docs"
url = "http://localhost:6333"

SYSTEM = (
    "Ты отвечаешь на вопросы по документации LangChain. "
    "Используй ТОЛЬКО фрагменты ниже. Если ответа в них нет — так и скажи. "
    "Отвечай по-русски, точно передавая смысл."
)


class RetrivedArgumentGeneration:

    def __init__(self, url: str, collection_name: str, top_k: int = 4):
        self.url = url
        self.collection_name = collection_name
        self.top_k = top_k
        self.embeddings = OpenAIEmbeddings(
            model="embeddinggemma-300m",
            api_key=os.getenv("OPENAI_API_KEY_EMBEDDING"),
            base_url=os.getenv("BASE_URL"),
            check_embedding_ctx_length=False,
            chunk_size=16,
            timeout=60,
        )
        self.llm = ChatOpenAI(
            model="deepseek-v4.1-flash-1017",
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("BASE_URL"),
            timeout=120,
            max_retries=3,
            extra_body={"reasoning_effort": "none"},   # не тратить токены на thinking
        )

    async def query(self, question: str, top_k: int | None = None) -> dict:
        """Один вызов = ответ + документы. Формат диктует пример Ragas."""
        top_k = top_k or self.top_k
        client = AsyncQdrantClient(url=self.url, timeout=15)
        try:
            vector = await self.embeddings.aembed_query(question)
            response = await client.query_points(
                collection_name=self.collection_name,
                query=vector,
                with_payload=True,
                limit=top_k,
            )
            points = response.points
        finally:
            await client.close()

        context = "\n\n".join(
            f"[{i}] source={p.payload.get('source', '?')}\n"
            f"{' '.join(p.payload.get('page_content', '').split())}"
            for i, p in enumerate(points, start=1)
        )
        message = await self.llm.ainvoke(
            [
                ("system", SYSTEM),
                ("human", f"Вопрос: {question}\n\nФрагменты:\n{context}"),
            ]
        )

        return {
            "answer": message.text,
            "retrieved_documents": [
                {
                    "content": p.payload.get("page_content", ""),
                    "metadata": {"source": p.payload.get("source", "")},
                    "score": p.score,
                }
                for p in points
            ],
        }