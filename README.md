# RAG From Scratch

A hands-on implementation of **6 types of RAG**, built from scratch using LangChain, Chroma, Cerebras (Qwen3-235B), and HuggingFace Embeddings.

Based on the [RAG From Scratch](https://github.com/langchain-ai/rag-from-scratch) video series by LangChain.

---

## Setup

```bash
make setup
# fill in your API keys in .env
```

---

## The 6 Types

1. **Naive RAG** (`01_naive_rag/`) — basic indexing, retrieval, generation
2. **Query Transformation** (`02_query_transformation/`) — Multi Query, RAG-Fusion, Decomposition, Step Back, HyDE
3. **Routing** (`03_routing/`) — Logical, Semantic, Query structuring
4. **Indexing** (`04_indexing/`) — Multi-representation, RAPTOR (ref), ColBERT (ref)
5. **Retrieval** (`05_retrieval/`) — Re-ranking (RRF), CRAG
6. **Generation** (`06_generation/`) — Self-RAG (ref), Long context impact (ref)

Each folder is **self-contained** with its own `README.md`, images, and one `.py` file per technique.

---

## Tech Stack

- **LLM**: Cerebras (`qwen-3-235b-a22b-instruct-2507`) — generous free tier, [signup](https://cloud.cerebras.ai/)
- **Embeddings**: HuggingFace (`all-mpnet-base-v2`) — open source, runs locally, no API key
- **Vector Store**: Chroma — open source (Apache 2.0), runs locally
- **Framework**: LangChain + LangGraph — open source (MIT)
- **Web Search**: Tavily (CRAG only) — generous free tier, [signup](https://tavily.com/)

---

## Run

```bash
make run          # run everything
make naive        # run just one section
make clean        # remove .env and temp files
```

---

## References

- [RAG From Scratch - Video Playlist](https://youtube.com/playlist?list=PLfaIDFEXuae2LXbO1_PKyVJiQ23ZztA0x)
- [RAG From Scratch - GitHub](https://github.com/langchain-ai/rag-from-scratch)
- [Cerebras Docs](https://inference-docs.cerebras.ai/)
