from qdrant_client import QdrantClient
from models import embedding_model, model

collection_name = 'langchain_docs'
url = 'http://localhost:6333'

SYSTEM = (
    "Ты отвечаешь на вопросы по документации LangChain. "
    "Используй ТОЛЬКО фрагменты ниже. Если ответа в них нет — так и скажи. "
    "В конце укажи номера использованных фрагментов, например [1][3].,"
    "Отвечай встегда только на русском языке максимально точно передавая смысл ответа"
)

class RetrivedArgumentGeneration:

    def __init__(self, url, collection_name):
        self.client = QdrantClient(url=url)
        self.collection_name = collection_name
        self.query = None

    def retriver(self, query, top_k=20):
        self.query = query

        vectore_query = embedding_model.embed_query(text=self.query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vectore_query,
            with_payload=True,
            limit=top_k
        ).points
        return response

    def generate_answer(self, chunks) -> str:
        context = "\n\n".join(
            f"[{i}] source={p.payload.get('source', '?')}\n"
            f"{' '.join(p.payload.get('page_content', '').split())}"
            for i, p in enumerate(chunks, start=1)
        )

        messages = [
            ("system", SYSTEM),
            ("human", f"Вопрос: {self.query}\n\nФрагменты:\n{context}"),
        ]
        response = model.invoke(messages)
        return response.text

    def main(self, query):
        relevant_chunks = self.retriver(query=query)
        answer = self.generate_answer(relevant_chunks)

        return answer

rag = RetrivedArgumentGeneration(url=url, collection_name=collection_name)
answer = rag.main(query='What are Agents?')
print(answer)