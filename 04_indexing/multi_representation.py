"""
Multi-representation Indexing — store summaries in the vector index for better semantic matching,
link them back to the full parent documents via MultiVectorRetriever for generation.
"""

import os
from dotenv import load_dotenv

os.environ["LANGCHAIN_TRACING_V2"] = "false"
load_dotenv()

import uuid
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.storage import InMemoryByteStore
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from langchain_cerebras import ChatCerebras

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
    loader2 = WebBaseLoader(
        "https://lilianweng.github.io/posts/2024-02-05-human-data-quality/"
    )
    docs.extend(loader2.load())

    chain = (
        {"doc": lambda x: x.page_content}
        | ChatPromptTemplate.from_template("Summarize the following document:\n\n{doc}")
        | ChatCerebras(model=MODEL, temperature=0)
        | StrOutputParser()
    )
    summaries = chain.batch(docs, {"max_concurrency": 5})

    vectorstore = Chroma(collection_name="summaries", embedding_function=embed)
    store = InMemoryByteStore()
    id_key = "doc_id"
    retriever = MultiVectorRetriever(
        vectorstore=vectorstore, byte_store=store, id_key=id_key
    )
    doc_ids = [str(uuid.uuid4()) for _ in docs]

    summary_docs = [
        Document(page_content=s, metadata={id_key: doc_ids[i]})
        for i, s in enumerate(summaries)
    ]
    retriever.vectorstore.add_documents(summary_docs)
    retriever.docstore.mset(list(zip(doc_ids, docs)))

    query = "Memory in agents"
    sub_docs = vectorstore.similarity_search(query, k=1)
    print(f"Summary: {sub_docs[0].page_content[:200]}")
    retrieved_docs = retriever.invoke(query)
    print(f"Full doc: {retrieved_docs[0].page_content[:200]}")
