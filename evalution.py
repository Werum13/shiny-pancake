from ragas import Dataset, experiment

import pandas as pd

from rag import RetrivedArgumentGeneration

collection_name = 'langchain_docs'
url = 'http://localhost:6333'


def create_ragas_dataset():
    dataset = Dataset(name='lc_eval', backend='local/csv', root_dir='.')
    data = pd.read_csv('testset.csv')
    rag = RetrivedArgumentGeneration(url=url, collection_name=collection_name)

    for index, row in data.iterrows():
        query = row['user_input']

        answer = rag.main(query=query)

        dataset.append(
            {"question": query, "expected_answer": answer}
        )

    dataset.save()
    return dataset

# examples/ragas_examples/improve_rag/evals.py
from ragas.metrics import DiscreteMetric

# Define correctness metric
correctness_metric = DiscreteMetric(
    name="correctness",
    prompt="""Compare the model response to the expected answer and determine if it's correct.

    Consider the response correct if it:
    1. Contains the key information from the expected answer
    2. Is factually accurate based on the provided context
    3. Adequately addresses the question asked

    Return 'pass' if the response is correct, 'fail' if it's incorrect.

    Question: {question}
    Expected Answer: {expected_answer}
    Model Response: {response}

    Evaluation:""",
        allowed_values=["pass", "fail"],
    )

rag = RetrivedArgumentGeneration(url=url, collection_name=collection_name)

@experiment()
async def evalute_rag(row, Rag, llm):

    query = row['user_input']
    model_response = rag.main(query=query)

    
    score = await correctness_metric.ascore(
        question=query,
        expected_answer=row["expected_answer"],
        response=model_response,
        llm=llm,
    )

    result = {
        **row,
        "model_response": model_response,
        "correctness_score": score.value,
        "correctness_reason": score.reason,
        "mlflow_trace_id": rag_response.get(
            "mlflow_trace_id", "N/A"
        ),  # MLflow trace ID for debugging (explained later)
        "retrieved_documents": [
            doc.get("content", "")[:200] + "..."
            if len(doc.get("content", "")) > 200
            else doc.get("content", "")
            for doc in rag_response.get("retrieved_documents", [])
        ],
    }

    return result