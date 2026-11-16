import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from typing import Any

load_dotenv()

model = ChatOpenAI(model='deepseek-v4.1-flash-1017', api_key=os.getenv('OPENAI_API_KEY'), base_url=os.getenv('BASE_URL'))

class EmbeddingPlusVibe(OpenAIEmbeddings):

    def embed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:


        response = self.client.create(model=self.model, input=texts)

        return [item.embedding for item in response.data]

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:

        response = self.client.create(
            model=self.model,
            input=text
        )

        return response.data[0].embedding

embedding_model = EmbeddingPlusVibe(model='embeddinggemma-300m', api_key=os.getenv('OPENAI_API_KEY_EMBEDDING'), base_url=os.getenv('BASE_URL'))
