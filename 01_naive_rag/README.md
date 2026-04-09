# 01 — Naive RAG

The simplest RAG pipeline: **index -> retrieve -> generate**.

![RAG Overview](images/rag_overview.png)

## How it works

![Indexing](images/indexing.png) ![Generation](images/generation.png)

1. **Load** a blog post via `WebBaseLoader`
2. **Split** text into chunks with `RecursiveCharacterTextSplitter`
3. **Embed** chunks with `HuggingFaceEmbeddings` (all-mpnet-base-v2), store in `Chroma`
4. **Retrieve** relevant chunks via similarity search
5. **Generate** an answer using `ChatCerebras` (Qwen3-235B)

## Run

```bash
uv run python 01_naive_rag/naive_rag.py
```
