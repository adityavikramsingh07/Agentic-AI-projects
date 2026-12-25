"""Stand-ins for the services that the agent tests use."""

from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.services.agents.context import Context


@pytest.fixture
def mock_opensearch_client() -> MagicMock:
    client = MagicMock()
    client.search_unified = Mock(
        return_value={
            "total": 2,
            "hits": [
                {
                    "chunk_text": "Transformers are neural network architectures based on self-attention mechanisms.",
                    "arxiv_id": "1706.03762",
                    "title": "Attention Is All You Need",
                    "authors": "Vaswani et al.",
                    "score": 0.95,
                    "section_name": "Introduction",
                },
                {
                    "chunk_text": "BERT is pre-trained on unlabelled text in both directions.",
                    "arxiv_id": "1810.04805",
                    "title": "BERT",
                    "authors": "Devlin et al.",
                    "score": 0.85,
                    "section_name": "Abstract",
                },
            ],
        }
    )
    return client


@pytest.fixture
def mock_jina_embeddings_client() -> MagicMock:
    client = MagicMock()
    client.embed_query = AsyncMock(return_value=[0.1] * 1024)
    return client


@pytest.fixture
def mock_ollama_client() -> MagicMock:
    """A model that answers "Test answer". Its structured output must be set by the test that needs it."""
    model = MagicMock()
    model.ainvoke = AsyncMock(return_value=AIMessage(content="Test answer"))
    client = MagicMock()
    client.get_langchain_model = Mock(return_value=model)
    return client


@pytest.fixture
def test_context(mock_ollama_client, mock_opensearch_client, mock_jina_embeddings_client) -> Context:
    return Context(
        ollama_client=mock_ollama_client,
        opensearch_client=mock_opensearch_client,
        embeddings_client=mock_jina_embeddings_client,
        langfuse_tracer=None,
    )


@pytest.fixture
def sample_human_message() -> HumanMessage:
    return HumanMessage(content="What is machine learning?")


@pytest.fixture
def sample_ai_message() -> AIMessage:
    return AIMessage(content="Machine learning finds patterns in data.")


@pytest.fixture
def sample_tool_message() -> ToolMessage:
    return ToolMessage(
        content="Transformers are neural network architectures based on self-attention mechanisms.",
        tool_call_id="call_1",
        name="retrieve_papers",
    )
