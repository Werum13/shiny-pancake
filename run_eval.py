"""Офлайн-эксперимент: считает метрики RAG и логирует их в LangSmith."""

import asyncio
import os

import instructor
import openai
import pandas as pd
from dotenv import load_dotenv

from openai import AsyncOpenAI

load_dotenv()

from langsmith import Client, aevaluate
from langsmith.evaluation import EvaluationResult
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
    ContextEntityRecall,
    AnswerRelevancy,
    AnswerCorrectness,

)
from ragas.embeddings import embedding_factory

from rag import RetrivedArgumentGeneration

DATASET_NAME = "lc-rag-golden-v3"
TOP_K = 10
LIMIT_ROWS = 5


def build_judge():
    client_cls = getattr(openai, "Async" + "Client")
    client = client_cls(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        timeout=120,
        max_retries=3,
    )


    return llm_factory(
        model="deepseek-v4.1-flash-1017",
        provider="custom",
        client=client,
        mode=instructor.Mode.MD_JSON,
        temperature=0.0,
        max_tokens=4096,
        reasoning_effort="none",
    )

def build_emb():
    emb_client=AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY_EMBEDDING"),
        base_url=os.getenv("BASE_URL"),
        timeout=120,
        max_retries=3,


    )
    
    return embedding_factory(
        model=os.getenv('EMBEDDING_MODEL'),
        provider='openai',
        client=emb_client
    )


def ensure_dataset(ls: Client) -> str:
    """Загружает testset.csv в LangSmith один раз."""
    if ls.has_dataset(dataset_name=DATASET_NAME):
        print(f"Датасет уже есть: {DATASET_NAME}")
        return DATASET_NAME

    df = pd.read_csv("testset.csv").head(LIMIT_ROWS)
    ds = ls.create_dataset(dataset_name=DATASET_NAME, description="LangChain docs golden set")
    ls.create_examples(
        dataset_id=ds.id,
        examples=[
            {
                "inputs": {"question": row["user_input"]},
                "outputs": {"reference": row["reference"]},
            }
            for _, row in df.iterrows()
        ],
    )
    print(f"Датасет создан: {DATASET_NAME} | примеров: {len(df)}")
    return DATASET_NAME


async def main():
    judge = build_judge()
    emb = build_emb()
    ls = Client()
    dataset_name = ensure_dataset(ls)

    rag = RetrivedArgumentGeneration(
        url="http://localhost:6333",
        collection_name = str(os.getenv('COLECTION_NAME')),
    )

    async def target(inputs: dict) -> dict:
        out = await rag.agent(inputs["question"])
        return {
            "answer": out["answer"],
            "contexts": [d["content"] for d in out["retrieved_documents"]],
            "sources": [d["metadata"]["source"] for d in out["retrieved_documents"]],
        }

    context_recall = ContextRecall(llm=judge)
    context_precision = ContextPrecisionWithReference(llm=judge)
    context_entity_recall = ContextEntityRecall(llm=judge)

    faithfulness = Faithfulness(llm=judge)
    answer_relevancy = AnswerRelevancy(llm=judge, embeddings=emb)

    answer_correctness = AnswerCorrectness(llm=judge, embeddings=emb)

    #retriver 

    async def eval_context_recall(outputs, reference_outputs, inputs, **kwargs):
        result = await context_recall.ascore(
            user_input=inputs["question"],
            retrieved_contexts=outputs["contexts"],
            reference=reference_outputs["reference"],
        )
        return EvaluationResult(key="context_recall", score=float(result.value))

    async def eval_context_precision(outputs, reference_outputs, inputs, **kwargs):
        result = await context_precision.ascore(
            user_input=inputs["question"],
            reference=reference_outputs["reference"],
            retrieved_contexts=outputs["contexts"],
        )
        return EvaluationResult(key="context_precision", score=float(result.value))

    async def eval_context_entery_recall(outputs, reference_outputs, inputs, **kwargs):
        results = await context_entity_recall.ascore(
            reference=reference_outputs['reference'],
            retrieved_contexts=outputs['contexts']
        )       
        return EvaluationResult(key='context_entity_recall', score=float(results.value))                

    ## generation

    async def eval_faithfulness(outputs, reference_outputs, inputs, **kwargs):
        result = await faithfulness.ascore(
            user_input=inputs["question"],
            response=outputs["answer"],
            retrieved_contexts=outputs["contexts"],
        )
        return EvaluationResult(key="faithfulness", score=float(result.value))

    async def eval_answer_relevancy(outputs, reference_outputs, inputs, **kwargs):
        results = await answer_relevancy.ascore(
            user_input=inputs['question'],
            response=outputs['answer']
        )
        return EvaluationResult(key='answer_relevancy', score=float(results.value))

    async def eval_answer_correctness(outputs, reference_outputs, inputs, **kwargs):
        results = await answer_correctness.ascore(
            user_input=inputs['question'],
            reference=reference_outputs['reference'],
            response=outputs['answer']
        )

        return EvaluationResult(key='answer_correctness', score=float(results.value))


    results = await aevaluate(
        target,
        data=dataset_name,
        evaluators=[eval_context_recall, eval_context_precision, eval_context_entery_recall, eval_faithfulness, eval_answer_relevancy, eval_answer_correctness],
        experiment_prefix=f"top{TOP_K}",
        metadata={"top_k": TOP_K, "model": os.getenv('BASE_MODEL')},
        max_concurrency=10,
    )
    print("Эксперимент:", results.experiment_name)


if __name__ == "__main__":
    asyncio.run(main())