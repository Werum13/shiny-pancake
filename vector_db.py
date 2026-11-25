from processing_docs import Prossesing_docs
from models import embedding_model

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams, PointStruct

from uuid import uuid5
import uuid

import traceback

collection_name = 'langchain_docs'
url = 'http://localhost:6333'

CHUNK_SIZE = 1000
CHUNK_OVERLAP = CHUNK_SIZE // 5

class Indexing:

    def __init__(self, url, collection_name):
        self.client = QdrantClient(url=url)
        self.collection_name = collection_name

        if not self.client.collection_exists(collection_name=collection_name):

            self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=768, distance=Distance.DOT),
                )

    def splitting_documents(self, docs: list[Document]) -> list[Document]:

        spliter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        chunks = spliter.split_documents(documents=docs)

        return chunks

    def get_embeddings(self, chunks: list[Document]) -> list[list[float]]:

        text_chunks = [chunk.page_content for chunk in  chunks]
        embeddings = embedding_model.embed_documents(text_chunks)

        return embeddings

    def add_chunks_to_db(self, vector, chunks):
        
        try:
            self.client.upsert(
                collection_name=collection_name, 
                points=models.Batch(
                    ids=[uuid5(namespace=uuid.NAMESPACE_URL, name=f"{chunk.page_content}\x00{chunk.metadata["source"]}") for chunk in chunks],
                    vectors=vector,
                    payloads = [
                {"page_content": chunk.page_content, **chunk.metadata}
                for chunk in chunks
                ]
                ),
                wait=True
                        )
            print(f'{len(vector)} векторов успешно добавленно в BD')
            return True

        except Exception as e:
            print(f'при добавлении произошла ошибка: {type(e).__name__}: {e}')
            traceback.print_exc()    
            return False



    def run(self):
        
        docs = Prossesing_docs().load_docs()
        print('1. Файлы открыты')
        chunks = self.splitting_documents(docs=docs)
        print('2. Файлы разбиты на chunks')
        vectors = self.get_embeddings(chunks=chunks)
        print('3. Преобразование в векторы')
        self.add_chunks_to_db(vector=vectors, chunks=chunks)
        print('4. Встраивание в БД')


indexing = Indexing(url=url, collection_name=collection_name)
indexing.run()
