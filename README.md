# arXiv Paper Curator

[![Tests](https://github.com/adityavikramsingh07/Agentic-AI-projects/actions/workflows/tests.yml/badge.svg)](https://github.com/adityavikramsingh07/Agentic-AI-projects/actions/workflows/tests.yml)

A research assistant that collects AI papers from arXiv, reads the PDFs and answers questions about them with sources. It has a normal RAG endpoint and an agent that checks its own search results.

> **This is my copy of a course project.** The project was made by [Jam With AI](https://github.com/jamwithai/arxiv-paper-curator) (Shirin Khosravi Jam and Shantanu Ladhwe) and is shared under the MIT License. I use it to learn, and I repaired and tested parts of it. See [What I changed](#what-i-changed). The full course text is in [COURSE.md](COURSE.md).

![Architecture of the last course week](static/week7_telegram_and_agentic_ai.png)

## Parts

| Part | Job |
|---|---|
| Airflow | Gets new papers every weekday and reads the PDFs |
| PostgreSQL | Stores the papers |
| OpenSearch | Finds text by words (BM25) and by meaning (vectors) |
| Ollama | Writes the answer with a local model |
| LangGraph | The agent: checks the question, searches, grades the results, rewrites the question if needed |
| Redis, Langfuse | Remember answers, record every step. Both are optional |
| FastAPI, Gradio, Telegram | The ways to ask |

## Start it

You need Docker, [uv](https://docs.astral.sh/uv/), 8 GB of memory and 20 GB of free disk space.

```bash
git clone https://github.com/adityavikramsingh07/Agentic-AI-projects.git
cd Agentic-AI-projects
cp .env.example .env
docker compose up --build -d                              # the first start takes several minutes
docker compose exec ollama ollama pull llama3.2:1b        # the local model
curl http://localhost:8000/api/v1/health
```

Then:

1. **Load papers.** Open Airflow on <http://localhost:8080> and start `arxiv_paper_ingestion`. The password is in `airflow/simple_auth_manager_passwords.json.generated`.
2. **Ask.** Use the API page on <http://localhost:8000/docs>, or the chat page: `uv run python gradio_launcher.py`, then <http://localhost:7861>.

```bash
curl -X POST http://localhost:8000/api/v1/ask-agentic \
  -H "Content-Type: application/json" \
  -d '{"query": "How do agents use tools?", "model": "llama3.2:1b"}'
```

For search by meaning, add a free [Jina](https://jina.ai/embeddings/) key as `JINA_API_KEY` in `.env`. Without it, `/ask` uses the word search only.

`.env.example` and `compose.yml` hold simple passwords for your own computer. Change them before you put this online.

## What I changed

| Problem in the original | Fix |
|---|---|
| `/ask` and `/stream` always failed with error 500. They called two tracing functions that no longer existed | Added `trace_rag_request` and `create_span` for Langfuse v3 |
| Sending feedback to Langfuse failed for the same kind of reason | Uses the v3 function |
| `/ask-agentic` ignored the `model` in the request and did not return the rewritten question | Both work |
| The whole API stopped when Redis was not running | It starts without the cache |
| 35 of 118 tests could not run, because their setup file was missing | Added the missing parts. Tests need no Docker now |
| The old tests also accepted errors 500 and 503, so they did not notice the broken endpoint | New tests check for a real answer |
| `make clean` ran `docker system prune`, which also removes things of other projects | Removes only this project's containers and data |

GitHub runs all tests after every change. I tested the code with stand-ins for the services, not a full Docker run.

## Tests

```bash
uv sync
uv run pytest
```

## Credits

Project, course and pictures: **[Jam With AI](https://jamwithai.substack.com)**, [original repository](https://github.com/jamwithai/arxiv-paper-curator), [MIT License](LICENSE).
Repairs and tests in this copy: Aditya Singh · [GitHub](https://github.com/adityavikramsingh07) · adityavsingh95@gmail.com
