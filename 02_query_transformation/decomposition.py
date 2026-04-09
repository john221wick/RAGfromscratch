"""
Decomposition — break a complex question into sub-questions, answer each independently, synthesize.

The LLM generates 3 sub-questions, each is answered with its own retrieval,
then all Q+A pairs are combined to produce the final answer.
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
    splits = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=300, chunk_overlap=50
    ).split_documents(docs)
    retriever = Chroma.from_documents(
        documents=splits, embedding=embed, collection_name="decomposition"
    ).as_retriever()
    llm = ChatCerebras(model=MODEL, temperature=0)

    prompt_decomposition = ChatPromptTemplate.from_template(
        """You are a helpful assistant that generates multiple sub-questions related to an input question.
The goal is to break down the input into a set of sub-problems / sub-questions that can be answered in isolation.
Generate multiple search queries related to: {question}
Output (3 queries):"""
    )

    generate_queries = (
        prompt_decomposition | llm | StrOutputParser() | (lambda x: x.split("\n"))
    )

    question = "What is task decomposition for LLM agents?"
    sub_questions = generate_queries.invoke({"question": question})

    rag_results = []
    for sub_q in sub_questions:
        retrieved_docs = retriever.invoke(sub_q)
        answer = llm.invoke(
            f"Context: {[doc.page_content for doc in retrieved_docs]}\n\nQuestion: {sub_q}"
        )
        rag_results.append(answer.content)

    context = ""
    for i, (q, a) in enumerate(zip(sub_questions, rag_results), start=1):
        context += f"Question {i}: {q}\nAnswer {i}: {a}\n\n"

    prompt = ChatPromptTemplate.from_template(
        """Here is a set of Q+A pairs:

{context}

Use these to synthesize an answer to the question: {question}"""
    )

    final_rag_chain = prompt | llm | StrOutputParser()
    print(final_rag_chain.invoke({"context": context.strip(), "question": question}))
