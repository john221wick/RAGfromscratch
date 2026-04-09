# 02 — Query Transformation

Rewriting or modifying the user's question for better retrieval.

![Query Transformations](images/query_transformations.png)

## Techniques

### [Multi Query](multi_query.py)

Generate 5 different versions of the question, retrieve for each, deduplicate.

![Multi Query](images/multi_query.png)

### [RAG-Fusion](rag_fusion.py)

Generate multiple query variants and combine results using **Reciprocal Rank Fusion** — each doc's score = sum of `1/(rank+k)` across all lists.

![RAG Fusion](images/rag_fusion.png)

### [Decomposition](decomposition.py)

Break the question into sub-questions, answer each with its own retrieval, synthesize a final answer.

![Decomposition](images/decomposition_individual.png)

### [Step Back](step_back.py)

Abstract the question to a more generic one, retrieve context for both, combine.

![Step Back](images/step_back.png)

### [HyDE](hyde.py)

Generate a hypothetical answer, use it as the retrieval query, then generate the real answer.

![HyDE](images/hyde.png)

## Run

```bash
uv run python 02_query_transformation/multi_query.py
uv run python 02_query_transformation/rag_fusion.py
uv run python 02_query_transformation/decomposition.py
uv run python 02_query_transformation/step_back.py
uv run python 02_query_transformation/hyde.py
```
