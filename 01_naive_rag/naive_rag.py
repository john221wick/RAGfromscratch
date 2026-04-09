"""
Naive RAG — the simplest pipeline: index documents, retrieve relevant chunks, generate an answer.

Load blog post via WebBaseLoader -> split into chunks with RecursiveCharacterTextSplitter
-> embed with HuggingFace (all-mpnet-base-v2) + Chroma -> retrieve -> generate with Cerebras.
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
from langchain_cerebras import ChatCerebras
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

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
    retriever = Chroma.from_documents(
        documents=splits, embedding=embed, collection_name="naive_rag"
    ).as_retriever()

    prompt = ChatPromptTemplate.from_template(
        """Answer the following question based only on the provided context:

<context>
{context}
</context>

Question: {input}"""
    )

    llm = ChatCerebras(model=MODEL, temperature=0)
    rag_chain = create_retrieval_chain(
        retriever, create_stuff_documents_chain(llm, prompt)
    )

    question = "What is Task Decomposition?"
    response = rag_chain.invoke({"input": question})
    print(f"Question: {question}")
    print(f"Answer: {response['answer']}")
