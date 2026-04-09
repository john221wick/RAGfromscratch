# 05 — Retrieval

Advanced retrieval strategies beyond simple similarity search.

![Retrieval Overview](images/retrieval_overview.png)

## Techniques

### [Re-ranking (RRF)](reranking.py)

Generate multiple query variants, retrieve for each, combine using Reciprocal Rank Fusion (score = `1/(rank+k)`).

![Re-ranking](images/reranking.png)

### [CRAG](crag.py)

Corrective RAG using LangGraph: grade docs for relevance, fall back to web search if irrelevant. Requires `TAVILY_API_KEY`.

## Run

```bash
uv run python 05_retrieval/reranking.py
uv run python 05_retrieval/crag.py
```
