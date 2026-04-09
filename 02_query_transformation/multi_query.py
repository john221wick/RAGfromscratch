"""
Multi Query — generate 5 different versions of the user question, retrieve for each, deduplicate results.

Overcomes limitations of distance-based similarity search by providing
multiple perspectives on the same question.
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


def get_unique_union(documents: list[list]):
    flattened_docs = [dumps(doc) for sublist in documents for doc in sublist]
    unique_docs = list(set(flattened_docs))
    return [loads(doc) for doc in unique_docs]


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
        documents=splits, embedding=embed, collection_name="multi_query"
    ).as_retriever()

    prompt_perspectives = ChatPromptTemplate.from_template(
        """You are an AI language model assistant. Your task is to generate five
different versions of the given user question to retrieve relevant documents from a vector
database. By generating multiple perspectives on the user question, your goal is to help
the user overcome some of the limitations of the distance-based similarity search.
Provide these alternative questions separated by newlines. Original question: {question}"""
    )

    generate_queries = (
        prompt_perspectives
        | ChatCerebras(model=MODEL, temperature=0)
        | StrOutputParser()
        | (lambda x: x.split("\n"))
    )

    retrieval_chain = generate_queries | retriever.map() | get_unique_union

    prompt = ChatPromptTemplate.from_template(
        """Answer the following question based on this context:

{context}

Question: {question}"""
    )

    final_rag_chain = (
        {"context": retrieval_chain, "question": itemgetter("question")}
        | prompt
        | ChatCerebras(model=MODEL, temperature=0)
        | StrOutputParser()
    )

    question = "What is task decomposition for LLM agents?"
    print(final_rag_chain.invoke({"question": question}))
