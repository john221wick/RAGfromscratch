"""
RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval) —
build a tree of document summaries for multi-level retrieval.

1. Split documents into leaf chunks
2. Embed chunks and cluster them (K-Means)
3. Summarize each cluster → creates a higher-level node
4. Store both leaf chunks and summaries in the vector store
5. Retrieve from the full tree for richer context

Paper: https://arxiv.org/pdf/2401.18059.pdf
"""

import os
from dotenv import load_dotenv

os.environ["LANGCHAIN_TRACING_V2"] = "false"
load_dotenv()

import bs4
import numpy as np
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_cerebras import ChatCerebras
from sklearn.cluster import KMeans

MODEL = "qwen-3-235b-a22b-instruct-2507"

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

    print(f"Leaf chunks: {len(splits)}")

    embeddings = embed.embed_documents([s.page_content for s in splits])
    X = np.array(embeddings)

    n_clusters = min(4, len(splits))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    llm = ChatCerebras(model=MODEL, temperature=0)
    summarize_prompt = ChatPromptTemplate.from_template(
        "Write a concise summary of the following documents:\n\n{docs}"
    )
    summarize_chain = summarize_prompt | llm | StrOutputParser()

    summary_docs = []
    for i in range(n_clusters):
        cluster_texts = [
            splits[j].page_content for j in range(len(splits)) if labels[j] == i
        ]
        combined = "\n\n---\n\n".join(cluster_texts)
        summary = summarize_chain.invoke({"docs": combined})
        summary_docs.append(
            Document(
                page_content=summary,
                metadata={"cluster": i, "type": "summary"},
            )
        )
        print(
            f"Cluster {i}: {len(cluster_texts)} chunks -> summary ({len(summary)} chars)"
        )

    all_docs = splits + summary_docs
    print(
        f"Total docs in tree: {len(all_docs)} ({len(splits)} leaves + {len(summary_docs)} summaries)"
    )

    vectorstore = Chroma.from_documents(
        documents=all_docs, embedding=embed, collection_name="raptor"
    )

    query = "What is memory in agents?"
    results = vectorstore.similarity_search(query, k=5)
    print(f"\nQuery: {query}")
    for i, doc in enumerate(results):
        doc_type = doc.metadata.get("type", "leaf")
        print(f"  [{i}] ({doc_type}) {doc.page_content[:150]}...")
