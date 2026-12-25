# Test configuration and shared fixtures
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from src.main import app

HIT = {
    "arxiv_id": "1706.03762v7",
    "title": "Attention Is All You Need",
    "chunk_text": "The Transformer is based on attention.",
    "score": 0.9,
}


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    """Async backend for testing."""
    return "asyncio"


@pytest.fixture
def services():
    """Stand-ins for the services, so that no test needs Docker."""
    opensearch = MagicMock()
    opensearch.health_check.return_value = True
    opensearch.setup_indices.return_value = {"hybrid_index": False}
    opensearch.search_unified.return_value = {"total": 1, "hits": [HIT]}

    embeddings = MagicMock()
    embeddings.embed_query = AsyncMock(return_value=[0.1] * 1024)

    async def stream(**kwargs):
        yield {"response": "Attention "}
        yield {"response": "is a weighting.", "done": True}

    ollama = MagicMock()
    ollama.generate_rag_answer = AsyncMock(return_value={"answer": "Attention is a weighting."})
    ollama.generate_rag_answer_stream = stream

    return {"opensearch": opensearch, "embeddings": embeddings, "ollama": ollama}


@pytest.fixture
async def client(services):
    """HTTP client for API testing with mocked services."""
    # src.main imports these functions by name, so they are replaced there
    with (
        patch("src.main.make_database"),
        patch("src.main.make_opensearch_client", return_value=services["opensearch"]),
        patch("src.main.make_embeddings_service", return_value=services["embeddings"]),
        patch("src.main.make_ollama_client", return_value=services["ollama"]),
        patch("src.main.make_arxiv_client"),
        patch("src.main.make_pdf_parser_service"),
        patch("src.main.make_cache_client", return_value=None),
        patch("src.main.make_telegram_service", return_value=None),
    ):
        async with LifespanManager(app) as manager:
            async with AsyncClient(transport=ASGITransport(app=manager.app), base_url="http://test") as client:
                yield client
