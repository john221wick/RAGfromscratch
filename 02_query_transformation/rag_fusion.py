"""
RAG-Fusion — generate multiple query variants, combine results using Reciprocal Rank Fusion.

Each document's fused score = sum of 1/(rank+k) across all ranked lists.
Documents appearing high in multiple lists get boosted.
"""

import os
from dotenv import load_dotenv

os.environ["LANGCHAIN_TRACING_V2"] = "false"
load_dotenv()

import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.load import dumps, loads
from langchain_cerebras import ChatCerebras
from operator import itemgetter

MODEL = "qwen-3-235b-a22b-instruct-2507"


def reciprocal_rank_fusion(results: list[list], k=60):
    fused_scores = {}
    for docs in results:
        for rank, doc in enumerate(docs):
            doc_str = dumps(doc)
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0
            fused_scores[doc_str] += 1 / (rank + k)
    return [
        (loads(doc), score)
        for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    ]


if __name__ == "__main__":
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs=dict(
            parse_only=bs4.SoupStrainer(
                class_=("post-content", "post-title", "post-header")
            )
        ),
    )
    docs = loader.load()
    splits = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=300, chunk_overlap=50
    ).split_documents(docs)
    retriever = Chroma.from_documents(
        documents=splits, embedding=embed, collection_name="rag_fusion"
    ).as_retriever()

    prompt_rag_fusion = ChatPromptTemplate.from_template(
        """You are a helpful assistant that generates multiple search queries based on a single input query.
Generate multiple search queries related to: {question}
Output (4 queries):"""
    )

    generate_queries = (
        prompt_rag_fusion
        | ChatCerebras(model=MODEL, temperature=0)
        | StrOutputParser()
        | (lambda x: x.split("\n"))
    )

    retrieval_chain_rag_fusion = (
        generate_queries | retriever.map() | reciprocal_rank_fusion
    )

    prompt = ChatPromptTemplate.from_template(
        """Answer the following question based on this context:

{context}

Question: {question}"""
    )

    final_rag_chain = (
        {"context": retrieval_chain_rag_fusion, "question": itemgetter("question")}
        | prompt
        | ChatCerebras(model=MODEL, temperature=0)
        | StrOutputParser()
    )

    question = "What is task decomposition for LLM agents?"
    print(final_rag_chain.invoke({"question": question}))
