# 03 — Routing

Directing queries to the most appropriate data source or processing pipeline.

![Routing](images/routing_overview.png)

## Techniques

### [Logical Routing](logical_routing.py)

Uses LLM structured output (function calling) to classify which data source a question should route to.

![Logical Routing](images/logical_routing.png)

### [Semantic Routing](semantic_routing.py)

Embeds both the query and candidate prompts, routes to the prompt with the highest cosine similarity. No LLM needed for routing.

![Semantic Routing](images/semantic_routing.png)

### [Query Structuring](query_structuring.py)

Converts natural language into a structured query with metadata filters (e.g., date ranges, view counts).

![Query Structuring](images/query_structuring.png)

## Run

```bash
uv run python 03_routing/logical_routing.py
uv run python 03_routing/semantic_routing.py
uv run python 03_routing/query_structuring.py
```
