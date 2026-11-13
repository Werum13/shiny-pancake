import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter



DOCS_BASE = "https://docs.langchain.com"

# Curated LangChain OSS pages for this tutorial. Expand this list or parse
# URLs from https://docs.langchain.com/llms.txt to index more of the site.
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

def get_langchain_document(doc_paths: list[str] | None = None):

    paths = doc_paths or DOC_PATHS
    docs : list[Document] = []

    for path in paths:

        url = f"{DOCS_BASE}/{path}.md"

        try:
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
        except requests.RequestException:
            continue

        source = f'{DOCS_BASE}/{path}'

        docs.append(Document(page_content=resp.text, metadata={source: source}))


    return docs

docs = get_langchain_document()
print(f"Loaded {len(docs)} documentation pages.")

def splitte_documents(docs: list[Document]):


    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    return chunks

chunks = splitte_documents(docs)
print(f'Split documentation into {len(chunks)} chunks.')

