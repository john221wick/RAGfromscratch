.PHONY: setup run naive query routing indexing retrieval generation clean

setup:
	cp -n .env.example .env
	uv sync

run: naive query routing indexing retrieval generation

naive:
	uv run python 01_naive_rag/naive_rag.py

query:
	uv run python 02_query_transformation/multi_query.py
	uv run python 02_query_transformation/rag_fusion.py
	uv run python 02_query_transformation/decomposition.py
	uv run python 02_query_transformation/step_back.py
	uv run python 02_query_transformation/hyde.py

routing:
	uv run python 03_routing/logical_routing.py
	uv run python 03_routing/semantic_routing.py
	uv run python 03_routing/query_structuring.py

indexing:
	uv run python 04_indexing/multi_representation.py
	uv run python 04_indexing/raptor.py

retrieval:
	uv run python 05_retrieval/reranking.py
	uv run python 05_retrieval/crag.py

generation:
	uv run python 06_generation/self_rag.py

clean:
	rm -rf .env chroma.sqlite3
