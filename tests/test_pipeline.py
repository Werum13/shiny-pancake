"""Без сетевых вызовов: настоящий граф LangChain, локальные ответы сервисов."""

import asyncio
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langsmith import tracing_context

from rag import RAG, main
from run_eval import ensure_dataset


class LocalModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "local"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if isinstance(last, ToolMessage) or last.content == "skip":
            reply = AIMessage(content="done")
        else:
            questions = last.content.split(",")
            reply = AIMessage(
                content="",
                tool_calls=[
                    {"id": str(i), "name": "retrieve", "args": {"question": question}}
                    for i, question in enumerate(questions)
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=reply)])


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        self.qdrant = self.enterContext(patch("rag.AsyncQdrantClient")).return_value
        self.qdrant.close = AsyncMock()
        self.jev = self.enterContext(patch("rag.AsyncTypeSafeClient")).return_value
        self.enterContext(patch("rag.ChatOpenAI", return_value=LocalModel()))
        self.embeddings = self.enterContext(patch("rag.OpenAIEmbeddings")).return_value
        self.rag = RAG("http://localhost:6333", "docs", top_k=4, rerank_k=2)

    async def test_parallel_questions_and_no_search(self):
        async def search(query, **kwargs):
            point = SimpleNamespace(payload={"page_content": query}, score=0.9)
            return SimpleNamespace(points=[point])

        self.embeddings.aembed_query = AsyncMock(side_effect=lambda question: question)
        self.qdrant.query_points = AsyncMock(side_effect=search)
        self.jev.system_one = AsyncMock(return_value=SimpleNamespace(
            nouls={"doc_0": SimpleNamespace(noul=0.8)}
        ))
        a, b = await asyncio.gather(self.rag.agent("a,c"), self.rag.agent("b"))
        self.assertEqual([d["content"] for d in a["retrieved_documents"]], ["a", "c"])
        self.assertEqual(b["retrieved_documents"][0]["content"], "b")
        self.assertEqual(self.qdrant.query_points.call_args.kwargs["limit"], 4)
        skipped = await self.rag.agent("skip")
        self.assertEqual(skipped["retrieved_documents"], [])
        self.assertEqual(skipped["answer"], "done")

    async def test_cli_prints_answer_and_distinct_sources(self):
        result = {
            "answer": "The answer.",
            "retrieved_documents": [{"metadata": {"source": "docs"}}] * 2,
        }
        self.jev.aclose = AsyncMock()
        output = StringIO()
        with (
            patch.dict("os.environ", {"COLECTION_NAME": "docs"}),
            patch.object(RAG, "agent", new=AsyncMock(return_value=result)) as ask,
            redirect_stdout(output),
        ):
            await main("question")
        ask.assert_awaited_once_with("question")
        self.assertEqual(output.getvalue().splitlines(), ["The answer.", "- docs"])
        self.jev.aclose.assert_awaited_once()

    async def test_rank_before_cutoff_and_include_threshold(self):
        self.embeddings.aembed_query = AsyncMock(return_value=[0.1])
        points = [
            SimpleNamespace(payload={"page_content": str(i)}, score=0.9)
            for i in range(4)
        ]
        self.qdrant.query_points = AsyncMock(return_value=SimpleNamespace(points=points))
        self.jev.system_one = AsyncMock(return_value=SimpleNamespace(nouls={
            f"doc_{i}": SimpleNamespace(noul=score)
            for i, score in enumerate([0.69, 0.7, 0.9, 0.8])
        }))
        _, docs = await self.rag.retrieve("question")
        self.assertEqual([d["content"] for d in docs], ["2", "3"])
        self.rag.rerank_k = 4
        _, docs = await self.rag.retrieve("question")
        self.assertEqual([d["content"] for d in docs], ["2", "3", "1"])


class DatasetTests(unittest.TestCase):
    def test_limit_and_stale_dataset(self):
        client = Mock()
        client.has_dataset.return_value = False
        name = ensure_dataset(client, 2)
        examples = client.create_examples.call_args.kwargs["examples"]
        self.assertEqual(len(examples), 2)
        self.assertNotEqual(name, ensure_dataset(client, 1))
        client.has_dataset.return_value = True
        client.list_examples.return_value = [SimpleNamespace(**e) for e in reversed(examples)]
        self.assertEqual(name, ensure_dataset(client, 2))
        client.list_examples.return_value = []
        with self.assertRaises(ValueError):
            ensure_dataset(client, 2)
