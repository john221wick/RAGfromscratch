# 04 — Indexing

Advanced strategies for how documents are indexed and represented.

![Indexing Overview](images/indexing_overview.png)

## Techniques

### [Multi-representation](multi_representation.py)

Store summaries in the vector index for better semantic matching, link them back to full parent documents via MultiVectorRetriever.

![Multi-representation](images/multi_representation.png)

### [RAPTOR](raptor.py)

Recursive Abstractive Processing for Tree-Organized Retrieval — clusters documents, generates summaries at multiple abstraction levels, builds a tree.

![RAPTOR](images/raptor.png)

Paper: https://arxiv.org/pdf/2401.18059.pdf

### [ColBERT](colbert.py)

Per-token contextual embeddings. Score = sum of max similarity of each query token to any document token. Available via RAGatouille.

## Run

```bash
uv run python 04_indexing/multi_representation.py
uv run python 04_indexing/raptor.py
uv run python 04_indexing/colbert.py
```
