from ragas import Dataset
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

a = create_ragas_dataset()
print(a)