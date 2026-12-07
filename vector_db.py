from processing_docs import Prossesing_docs
from models import embedding_model

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams, PointStruct

from uuid import uuid5
import uuid

import traceback
import logging

import os

collection_name = os.getenv('COLECTION_NAME')
url = 'http://localhost:6333'

CHUNK_SIZE = 1000
CHUNK_OVERLAP = CHUNK_SIZE // 5

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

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
        logger.info(f'Файлы открыты: {len(docs)}')
        chunks = self.splitting_documents(docs=docs)
        logger.info(f'Файлы разбиты на chunks: {len(chunks)}')
        vectors = self.get_embeddings(chunks=chunks)
        logger.info('Преобразование в векторы')
        self.add_chunks_to_db(vector=vectors, chunks=chunks)
        logger.info('Встраивание в БД')

if __name__ == '__main__':
    indexing = Indexing(url=url, collection_name=collection_name)
    indexing.run()
