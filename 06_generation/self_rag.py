"""
Self-RAG — the model self-reflects on its output: decides when to retrieve,
grades document relevance, checks for hallucination, evaluates utility.
If problems detected, re-retrieve or re-generate.

Paper: https://arxiv.org/abs/2310.11511
Ref: https://github.com/langchain-ai/langgraph/blob/main/examples/rag/langgraph_self_rag.ipynb
"""

if __name__ == "__main__":
    print("Self-RAG: Self-Reflective Retrieval-Augmented Generation")
    print("Paper: https://arxiv.org/abs/2310.11511")
    print(
        "Ref: https://github.com/langchain-ai/langgraph/blob/main/examples/rag/langgraph_self_rag.ipynb"
    )
    print()
    print("Workflow:")
    print("  1. Decide if retrieval is needed")
    print("  2. If yes, retrieve documents")
    print("  3. Grade document relevance")
    print("  4. Generate answer from relevant documents")
    print("  5. Check if generation is grounded (no hallucination)")
    print("  6. Check if generation is useful")
    print("  7. If hallucination or not useful -> re-generate or re-retrieve")
