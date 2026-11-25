import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

model = ChatOpenAI(model='deepseek-v4.1-flash-1017', api_key=os.getenv('OPENAI_API_KEY'), base_url=os.getenv('BASE_URL'))

embedding_model = OpenAIEmbeddings(
    model="embeddinggemma-300m",
    api_key=os.getenv("OPENAI_API_KEY_EMBEDDING"),
    base_url=os.getenv("BASE_URL"),
    check_embedding_ctx_length=False,
    chunk_size=16,
    timeout=120,
    max_retries=3,
)
