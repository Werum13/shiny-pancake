import asyncio
import os
from typing import Any, Dict

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas import Dataset, experiment
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from ragas.metrics import DiscreteMetric

from ragas.metrics.collections import ContextRecall, ContextPrecisionWithReference, ContextEntityRecall, Faithfulness, AnswerRelevancy, AnswerCorrectness

from rag import RetrivedArgumentGeneration

import mlflow
from openai import OpenAI
import json



load_dotenv()

collection_name = "langchain_docs"
url = "http://localhost:6333"




def create_ragas_dataset() -> Dataset:
    dataset = Dataset(name="lc_eval", backend="local/csv", root_dir=".")
    df = pd.read_csv("testset.csv")
    for _, row in df.iterrows():
        dataset.append(
            {
                "question": row["user_input"],
                "expected_answer": row["reference"],
            }
        )
    dataset.save()
    return dataset


@experiment()
async def evaluate_rag(row: Dict[str, Any], rag, llm, emb) -> Dict[str, Any]:
    rag_response = await rag.query(row["question"], top_k=10)
    model_response = rag_response.get("answer", "")
    model_retriver_response = rag_response.get('retrieved_documents', {})




    #retriver 

    context_recall = ContextRecall(llm=llm)

    context_recall_score = await context_recall.ascore(
        user_input=row["question"],
        retrieved_contexts=[model_retriver_response['content']],
        reference=row['expected_answer']
    )

    context_precision_with_reference = ContextPrecisionWithReference(llm=llm)

    context_precision_with_reference_score = await context_precision_with_reference.ascore(
        user_input=row["question"],
        retrieved_contexts=[model_retriver_response['content']],
        reference=row['expected_answer']
        )
    
    context_entity_recall = ContextEntityRecall(llm=llm)
    context_entity_recall_score = await context_entity_recall.ascore(
        reference=row['expected_answer'],
        retrieved_contexts=model_retriver_response['content']
    )

    ## generation


    faithfulness = Faithfulness(llm=llm)
    faithfulness_score = await faithfulness.ascore(
        user_input=row['question'],
        response=model_response,
        retrieved_contexts=model_retriver_response['content']
    )

    answer_relevancy = AnswerRelevancy(llm=llm, embeddings=emb)
    answer_relevancy_score = await answer_relevancy.ascore(
        user_input=row['question'],
        response=model_response
    )

    ## end_to_end

    answer_correctness = AnswerCorrectness(llm=llm, embeddings=emb)
    answer_correctness_score = await answer_correctness.ascore(
        user_input=row['question'],
        reference=row['expected_answer'],
        response=model_response
    )

    discrete_metric = DiscreteMetric(
    name="correctness",
    prompt=(
        "Сравни ответ модели с эталонным ответом и определи, верный он или нет.\n"
        "Ответ верный, если: 1) содержит ключевую информацию эталона; "
        "2) фактически точен; 3) отвечает на заданный вопрос.\n"
        "Верни 'pass' если верно, 'fail' если нет.\n\n"
        "Вопрос: {question}\n"
        "Эталонный ответ: {expected_answer}\n"
        "Ответ модели: {response}\n\n"
        "Оценка:"
    ),
    allowed_values=["pass", "fail"],
    )

    discrete_metric_score = await discrete_metric.ascore(
        llm=llm, 
        question=row['question'],
        response=model_response,
        expected_answer=row['expected_answer']
    )

    return {
        **row,
        "model_response": model_response,
        'context_recall_score': context_recall_score.value,
        'context_precision_with_reference_score': context_precision_with_reference_score.value,
        'context_entity_recall_score': context_entity_recall_score.value,
        'faithfulness_score': faithfulness_score.value,
        'answer_relevancy_score': answer_relevancy_score.value,
        'answer_correctness_score': answer_correctness_score.value,
        'discrete_metric_score': discrete_metric_score.value,
        "mlflow_trace_id": rag_response.get(
            "mlflow_trace_id", "N/A"
        ), 
        "retrieved_documents": [
            doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"]
            for doc in rag_response.get("retrieved_documents", [])
        ],
    }


async def main():
    dataset = create_ragas_dataset()

    client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        timeout=120,
        max_retries=3,
    )

    emb_client= AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY_EMBEDDING"),
        base_url=os.getenv("BASE_URL"),
        timeout=120,
        max_retries=3,


    )


    llm = llm_factory(
        model="deepseek-v4.1-flash-1017",
        provider="custom",
        client=client,
        temperature=0.2,
        max_tokens=4096,
        reasoning_effort="none",
    )

    embedding = embedding_factory(
        model='embeddinggemma-300m',
        provider='openai',
        client=emb_client,


    )

    rag = RetrivedArgumentGeneration(url=url, collection_name=collection_name)
    results = await evaluate_rag.arun(dataset, name="rag-eval-1", rag=rag, llm=llm, emb=embedding)

    # passed = sum(1 for r in results if r.get("correctness_score") == "pass")
    # print(f"Результат: {passed}/{len(results)} ({passed / len(results) * 100:.0f}%)")


    # with open('check.json', 'w') as f:
    #     json.dump(results_list, f, indent=4)

    print(results)

    return results

    


if __name__ == "__main__":
    asyncio.run(main())