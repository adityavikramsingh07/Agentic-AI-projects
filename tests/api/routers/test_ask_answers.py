"""The other tests also accept an error 500 or 503. These ones check that an answer really comes back."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import redis
from langfuse import Langfuse
from langfuse._client.span import LangfuseSpan
from src.config import get_settings
from src.services.cache.factory import make_cache_client
from src.services.langfuse.client import LangfuseTracer

QUESTION = {"query": "What is attention?", "model": "llama3.2:3b"}


async def test_ask_returns_an_answer_with_its_source(client, services):
    response = await client.post("/api/v1/ask", json=QUESTION)

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["answer"] == "Attention is a weighting."
    assert data["sources"] == ["https://arxiv.org/pdf/1706.03762.pdf"]
    assert services["ollama"].generate_rag_answer.call_args.kwargs["model"] == "llama3.2:3b"


async def test_stream_sends_sources_then_text_then_done(client):
    response = await client.post("/api/v1/stream", json=QUESTION)

    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[0]["sources"] == ["https://arxiv.org/pdf/1706.03762.pdf"]
    assert "".join(event.get("chunk", "") for event in events) == "Attention is a weighting."
    assert events[-1]["done"] is True


async def test_ask_says_so_when_nothing_is_found(client, services):
    services["opensearch"].search_unified.return_value = {"total": 0, "hits": []}
    response = await client.post("/api/v1/ask", json=QUESTION)

    assert response.status_code == 200
    assert "couldn't find" in response.json()["answer"]


async def test_ask_works_with_tracing_on(client):
    """`spec` makes the test fail if the code calls something that Langfuse v3 does not have."""
    langfuse, span, child = MagicMock(spec=Langfuse), MagicMock(spec=LangfuseSpan), MagicMock(spec=LangfuseSpan)
    langfuse.start_span.return_value = span
    span.start_span.return_value = child
    tracer = LangfuseTracer(SimpleNamespace(langfuse=SimpleNamespace(enabled=False)))
    tracer.client = langfuse

    with patch("src.main.app.state.langfuse_tracer", tracer):
        response = await client.post("/api/v1/ask", json=QUESTION)

    assert response.status_code == 200, response.text
    names = [call.kwargs["name"] for call in span.start_span.call_args_list]
    assert names == ["query_embedding", "search_retrieval", "prompt_construction", "llm_generation"]
    span.end.assert_called_once()


def test_api_starts_without_redis():
    with patch("src.services.cache.factory.redis.Redis") as make_redis:
        make_redis.return_value.ping.side_effect = redis.ConnectionError("refused")
        assert make_cache_client(get_settings()) is None


def test_feedback_uses_a_function_that_exists():
    tracer = LangfuseTracer(SimpleNamespace(langfuse=SimpleNamespace(enabled=False)))
    tracer.client = MagicMock(spec=Langfuse)
    assert tracer.submit_feedback(trace_id="abc", score=1.0) is True
