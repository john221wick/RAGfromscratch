"""
ColBERT (Contextual Late Interaction over BERT) — per-token embeddings for finer-grained retrieval.

Standard embeddings: one vector per document.
ColBERT: one vector per TOKEN, scored by sum of max-similarity per query token.

Implementation via RAGatouille: https://github.com/bclavie/RAGatouille

NOTE: Requires Python <=3.12 (the `voyager` dependency has no 3.13 wheel).
If you're on Python <=3.12, install: pip install ragatouille
"""

import os
from dotenv import load_dotenv

os.environ["LANGCHAIN_TRACING_V2"] = "false"
load_dotenv()

import sys

if __name__ == "__main__":
    if sys.version_info >= (3, 13):
        print("ColBERT via RAGatouille is NOT available on Python 3.13+")
        print("The 'voyager' dependency only builds up to Python 3.12.")
        print()
        print("To use ColBERT, create a virtual environment with Python 3.12:")
        print("  uv venv --python 3.12 .venv312")
        print("  source .venv312/bin/activate")
        print("  pip install ragatouille")
        print()
        print("Then run:")
        print("  from ragatouille import RAGPretrainedModel")
        print('  RAG = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")')
        print(
            '  RAG.index(collection=["your document text"], index_name="my-index", split_documents=True)'
        )
        print('  results = RAG.search(query="your query", k=3)')
        print()
        print("Reference: https://github.com/bclavie/RAGatouille")
        print("Paper: https://arxiv.org/abs/2004.12832")
    else:
        try:
            from ragatouille import RAGPretrainedModel

            RAG = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")
            RAG.index(
                collection=["Sample document for indexing"],
                index_name="colbert-demo",
                max_document_length=180,
                split_documents=True,
            )
            results = RAG.search(query="test query", k=3)
            print(results)
        except ImportError:
            print("RAGatouille not installed. Run: pip install ragatouille")
            print("Reference: https://github.com/bclavie/RAGatouille")
