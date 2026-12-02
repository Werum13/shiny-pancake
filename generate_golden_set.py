from vector_db import Indexing
from processing_docs import Prossesing_docs
from openai import AsyncOpenAI, OpenAI

import instructor

from ragas.llms.base import InstructorLLM, InstructorModelArgs, llm_factory
from ragas.embeddings.base import  embedding_factory
from ragas.testset.graph import KnowledgeGraph
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer
from ragas.testset.synthesizers.multi_hop.specific import MultiHopSpecificQuerySynthesizer
from ragas.run_config import RunConfig


from langchain_openai import OpenAIEmbeddings


import asyncio
import logging
import os
from dotenv import load_dotenv

load_dotenv()

collection_name = os.getenv('COLECTION_NAME')
url = 'http://localhost:6333'

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Load_docs(Indexing):

    def __init__(self, url, collection_name):
        super().__init__(url, collection_name)

    def run(self):
        docs = Prossesing_docs().load_docs()
        chunks = self.splitting_documents(docs=docs)
        return chunks


async def main():


    logger.info('Загрузка документов')
    documents = Load_docs(url=url, collection_name=collection_name).run()

    client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'), base_url=os.getenv('BASE_URL'), timeout=60.0, max_retries=5)
    ragas_llm = llm_factory(
        model="deepseek-v4.1-flash-1017",
        provider="custom",
        client=client,
        mode=instructor.Mode.MD_JSON,
        temperature=0.2,
        max_tokens=4096, 
        reasoning_effort="none"
    )

    # emb_lc = OpenAIEmbeddings(
    #     api_key=os.getenv('OPENAI_API_KEY_EMBEDDING'),
    #     base_url=os.getenv('BASE_URL'),
    #     model='embeddinggemma-300m',
    #     check_embedding_ctx_length = False
    # )

    emb_client = OpenAI(
        api_key=os.getenv('OPENAI_API_KEY_EMBEDDING'),
        base_url=os.getenv('BASE_URL')
    )

    ragas_emb = embedding_factory(
            provider='openai',
            model='embeddinggemma-300m',
            client=emb_client
            )

    logger.info(f"--- Запуск генерации Knowledge Graph (страниц: {len(documents)}) ---")



    try:

        distribution = [
                (SingleHopSpecificQuerySynthesizer(llm=ragas_llm), 1.0)
        ]

        try:
            kg = KnowledgeGraph.load('embeddings_dump.json')
            generator = TestsetGenerator(llm=ragas_llm, embedding_model=ragas_emb, knowledge_graph=kg)
            testset = generator.generate(
                testset_size=100,
                
                run_config=RunConfig(max_workers=2, timeout=300),
            )



        except FileNotFoundError:



            kg = KnowledgeGraph()
            generator = TestsetGenerator(llm=ragas_llm, embedding_model=ragas_emb, knowledge_graph=kg)
        

            distribution = [
                (SingleHopSpecificQuerySynthesizer(llm=ragas_llm), 0.5),
                (MultiHopSpecificQuerySynthesizer(llm=ragas_llm), 0.5)
            ]

            testset = generator.generate_with_chunks(
                chunks=documents,
                testset_size=20,
                query_distribution=distribution,
                run_config=RunConfig(max_workers=2, timeout=300),
                raise_exceptions=False,
                
            )
        finally:



            generator.knowledge_graph.save(path='embeddings_dump.json')

        df = testset.to_pandas()
        logger.info("Генерация успешно завершена!")

        df.to_csv('testset_v3.csv', index=False)
        logger.info(f"Golden Set сохранен")

    except Exception as e:
        logger.error(f"Ошибка при генерации: {e}")

if __name__ == "__main__":
    asyncio.run(main())