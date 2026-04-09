"""
ColBERT — per-token contextual embeddings via RAGatouille.

Each token gets its own contextually-influenced embedding (not per-document).
Score = sum of max similarity of each query token to any document token.

Requires Python <=3.12. Install: pip install -U ragatouille
https://github.com/bclavie/RAGatouille
"""

if __name__ == "__main__":
    print("ColBERT via RAGatouille")
    print("https://github.com/bclavie/RAGatouille")
    print()
    print("Usage:")
    print('  RAG = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")')
    print(
        '  RAG.index(collection=[doc], index_name="my-index", max_document_length=180, split_documents=True)'
    )
    print('  results = RAG.search(query="your query", k=3)')
