import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings


from models import embedding_model, EmbeddingPlusVibe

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
    "oss/python/langgraph/quickstart",
]


CHUNK_SIZE = 1000
CHUNK_OVERLAP = CHUNK_SIZE // 5



def get_documents() -> list[Document]:

    docs: list[Document] = []

    for path in DOC_PATHS:

        url = f'{DOCS_BASE}/{path}.md'

        try:
            responce = requests.get(url=url)
            responce.raise_for_status()

        except requests.RequestException:

            continue

        docs.append(Document(page_content=responce.text, metadata={'source': f'{DOCS_BASE}/{path}'}))


    return docs

        
def splitting_documents(docs: list[Document]):

    spliter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    chunks = spliter.split_documents(documents=docs)

    return chunks



def get_embeddings(chunks):


    text_chunks = [chunk.page_content for chunk in  chunks]

    print(type(text_chunks[0]))
    print(text_chunks[0][:100])

    embeddings = embedding_model.embed_documents(text_chunks)

    return embeddings


def main():
    docs = get_documents()
    chunks = splitting_documents(docs)
    print(chunks[:2])
    embd = get_embeddings(chunks[:2])
    print(embd)

main()