# 06 — Generation

Advanced strategies for the generation step.

## Techniques

### [Self-RAG](self_rag.py)

The model self-reflects: grades document relevance, checks for hallucination, evaluates answer utility. If problems detected, rewrites query or re-generates.

Paper: https://arxiv.org/abs/2310.11511

### [Long Context Impact](long_context.py)

Key findings on whether long context windows (128k+ tokens) eliminate the need for RAG.

## Run

```bash
uv run python 06_generation/self_rag.py
uv run python 06_generation/long_context.py
```
