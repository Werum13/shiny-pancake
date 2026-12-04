import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from qdrant_client import AsyncQdrantClient

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

collection_name = os.getenv('COLECTION_NAME')
url = "http://localhost:6333"

SYSTEM = (
    "Ты отвечаешь на вопросы по документации LangChain. "
    "Используй ТОЛЬКО фрагменты ниже. Если ответа в них нет — так и скажи. "
    "Отвечай отвечай на языке источника"
)


class RetrivedArgumentGeneration:

    def __init__(self, url: str, collection_name: str, top_k: int = 20):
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

        self.retiver_content: dict = {}
    @traceable(name='rag_query', run_type='chain')
    async def retriver(self, question: str, top_k: int = 20):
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

        content = f"Вопрос: {question}\n\nФрагменты:\n{context}"

        # a = {'run_id': str(run.id) if run is not None else None,
        #     "retrieved_documents": [
        #         {
        #             "content": p.payload.get("page_content", ""),
        #             "metadata": {"source": p.payload.get("source", "")},
        #             "score": p.score,
        #         }
        #         for p in points
        #     ],}

        self.retiver_content = {
            "retrieved_documents": [
                {
                    "content": p.payload.get("page_content", ""),
                    "metadata": {"source": p.payload.get("source", "")},
                    "score": p.score,
                }
                for p in points
            ],}

        

        return content        


    async def agent(self, question: str):

        run = get_current_run_tree()

        retriever_tool = tool(self.retriver)

        graph = create_agent(
            model=self.llm,
            tools=[retriever_tool],
            system_prompt=SYSTEM,
        )

        inputs = {
            "messages": [
                {"role": "user", "content": question}
            ]
        }


        final_text = ""

        async for chunk in graph.astream(inputs, stream_mode="updates"):
            if "model" in chunk:
                message = chunk["model"]["messages"][-1]

                if message.type == "ai":
                    final_text = message.content

 
        return self.retiver_content | {
            "answer": final_text,
            'run_id': str(run.id) if run is not None else None,
        }
    
if __name__ == '__main__':
    import asyncio

    rag = RetrivedArgumentGeneration(
        collection_name=str(collection_name),
        url=url
    )

    asyncio.run(
        rag.agent(
            question="How does create_agent function as a harness in LangChain?"
        )
    )