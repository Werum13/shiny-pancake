"""Оценка ответов и поиска на testset_v3.csv через Ragas и LangSmith."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
from collections import Counter
from itertools import islice
from pathlib import Path

import instructor
from openai import AsyncOpenAI
from langsmith import Client, aevaluate
from langsmith.evaluation import EvaluationResult

from rag import CHAT_MODEL, EMBEDDING_MODEL, QDRANT_URL, RAG

TESTSET = Path(__file__).with_name("testset_v3.csv")


def build_judge():
    from ragas.llms import llm_factory

    client = AsyncOpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["BASE_URL"],
        timeout=120,
        max_retries=3,
    )
    return llm_factory(
        model=CHAT_MODEL,
        provider="custom",
        client=client,
        mode=instructor.Mode.MD_JSON,
        temperature=0.0,
        max_tokens=4096,
        reasoning_effort="none",
    )


def build_emb():
    from ragas.embeddings import embedding_factory

    client = AsyncOpenAI(
        api_key=os.environ["OPENAI_API_KEY_EMBEDDING"],
        base_url=os.environ["BASE_URL"],
        timeout=120,
        max_retries=3,
    )
    return embedding_factory(
        model=os.getenv("EMBEDDING_MODEL") or EMBEDDING_MODEL,
        provider="openai",
        client=client,
    )


def ensure_dataset(ls: Client, limit: int) -> str:
    """Не переиспользуем чужую выборку под старым именем эксперимента."""
    with TESTSET.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            (row["user_input"], row["reference"])
            for row in islice(csv.DictReader(stream), limit)
        ]
    if not rows or len(rows) != limit or not all(q and r for q, r in rows):
        raise ValueError(f"В {TESTSET.name} нет {limit} полных примеров")

    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:12]
    name = f"lc-rag-golden-v3-{limit}-{digest}"
    if ls.has_dataset(dataset_name=name):
        existing = Counter(
            (ex.inputs.get("question"), (ex.outputs or {}).get("reference"))
            for ex in ls.list_examples(dataset_name=name)
        )
        if existing != Counter(rows):
            raise ValueError(f"Примеры в LangSmith не совпадают с {TESTSET.name}: {name}")
    else:
        ds = ls.create_dataset(dataset_name=name, description=TESTSET.name)
        ls.create_examples(
            dataset_id=ds.id,
            examples=[
                {"inputs": {"question": q}, "outputs": {"reference": r}}
                for q, r in rows
            ],
        )
    return name


async def main(limit: int, top_k: int):
    from ragas.metrics.collections import (
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
        ContextEntityRecall,
        AnswerRelevancy,
        AnswerCorrectness,
    )

    rag = RAG(QDRANT_URL, os.environ["COLECTION_NAME"], rerank_k=top_k)
    judge = build_judge()
    emb = build_emb()
    dataset_name = ensure_dataset(Client(), limit)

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

    async def eval_context_entity_recall(outputs, reference_outputs, inputs, **kwargs):
        result = await context_entity_recall.ascore(
            reference=reference_outputs["reference"],
            retrieved_contexts=outputs["contexts"]
        )
        return EvaluationResult(key="context_entity_recall", score=float(result.value))

    async def eval_faithfulness(outputs, reference_outputs, inputs, **kwargs):
        result = await faithfulness.ascore(
            user_input=inputs["question"],
            response=outputs["answer"],
            retrieved_contexts=outputs["contexts"],
        )
        return EvaluationResult(key="faithfulness", score=float(result.value))

    async def eval_answer_relevancy(outputs, reference_outputs, inputs, **kwargs):
        result = await answer_relevancy.ascore(
            user_input=inputs["question"],
            response=outputs["answer"]
        )
        return EvaluationResult(key="answer_relevancy", score=float(result.value))

    async def eval_answer_correctness(outputs, reference_outputs, inputs, **kwargs):
        result = await answer_correctness.ascore(
            user_input=inputs["question"],
            reference=reference_outputs["reference"],
            response=outputs["answer"]
        )

        return EvaluationResult(key="answer_correctness", score=float(result.value))

    try:
        results = await aevaluate(
            target,
            data=dataset_name,
            evaluators=[
                eval_context_recall,
                eval_context_precision,
                eval_context_entity_recall,
                eval_faithfulness,
                eval_answer_relevancy,
                eval_answer_correctness,
            ],
            experiment_prefix=f"top{top_k}",
            metadata={"top_k": top_k, "candidates": rag.top_k, "model": CHAT_MODEL},
            max_concurrency=10,
        )
        print("Эксперимент:", results.experiment_name)
    finally:
        await rag.jev_client.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=5, help="Сколько первых строк взять (5)")
    parser.add_argument("--top-k", type=int, default=10, help="Лимит после JEV за вызов (10)")
    args = parser.parse_args()
    if args.limit < 1 or not 1 <= args.top_k <= 50:
        parser.error("--limit должен быть положительным, --top-k от 1 до 50")
    asyncio.run(main(args.limit, args.top_k))
