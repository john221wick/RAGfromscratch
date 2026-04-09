"""
Self-RAG (Self-Reflective RAG) — the model self-reflects at every step:
1. Retrieve documents and grade relevance
2. If no relevant docs, rewrite the query and re-retrieve
3. Generate an answer from relevant docs
4. Check if the answer is grounded (no hallucination)
5. Check if the answer actually addresses the question
6. If hallucinated -> re-generate; if not useful -> rewrite query and re-retrieve

Paper: https://arxiv.org/abs/2310.11511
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
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Literal

MODEL = "qwen-3-235b-a22b-instruct-2507"


class GradeDocuments(BaseModel):
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


class GradeHallucinations(BaseModel):
    binary_score: str = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )


class GradeAnswer(BaseModel):
    binary_score: str = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


class GraphState(TypedDict):
    question: str
    generation: str
    documents: list


def build_app():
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
        documents=splits, embedding=embed, collection_name="self_rag"
    ).as_retriever()
    llm = ChatCerebras(model=MODEL, temperature=0)

    grade_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a grader assessing relevance of a retrieved document to a user question. "
                "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. "
                "Give a binary score 'yes' or 'no'.",
            ),
            ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}"),
        ]
    )
    retrieval_grader = grade_prompt | llm.with_structured_output(GradeDocuments)

    hallucination_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. "
                "Give a binary score 'yes' or 'no'. 'Yes' means the answer is grounded in the facts.",
            ),
            ("human", "Set of facts:\n\n{documents}\n\nLLM generation: {generation}"),
        ]
    )
    hallucination_grader = hallucination_prompt | llm.with_structured_output(
        GradeHallucinations
    )

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a grader assessing whether an answer addresses / resolves a question. "
                "Give a binary score 'yes' or 'no'. 'Yes' means the answer resolves the question.",
            ),
            ("human", "User question:\n\n{question}\n\nLLM generation: {generation}"),
        ]
    )
    answer_grader = answer_prompt | llm.with_structured_output(GradeAnswer)

    re_write_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a question re-writer that converts an input question to a better version "
                "optimized for vectorstore retrieval. Look at the input and try to reason about "
                "the underlying semantic intent / meaning.",
            ),
            (
                "human",
                "Here is the initial question:\n\n{question}\nFormulate an improved question.",
            ),
        ]
    )
    question_rewriter = re_write_prompt | llm | StrOutputParser()

    rag_prompt = ChatPromptTemplate.from_template(
        """Answer the following question based on this context:

{context}

Question: {question}"""
    )
    rag_chain = rag_prompt | llm | StrOutputParser()

    def retrieve(state):
        print("---RETRIEVE---")
        return {
            "documents": retriever.invoke(state["question"]),
            "question": state["question"],
        }

    def generate(state):
        print("---GENERATE---")
        docs = state["documents"]
        generation = rag_chain.invoke({"context": docs, "question": state["question"]})
        return {
            "documents": docs,
            "question": state["question"],
            "generation": generation,
        }

    def grade_documents(state):
        print("---GRADE DOCUMENTS---")
        filtered_docs = []
        for d in state["documents"]:
            score = retrieval_grader.invoke(
                {"question": state["question"], "document": d.page_content}
            )
            if score.binary_score == "yes":
                filtered_docs.append(d)
        return {"documents": filtered_docs, "question": state["question"]}

    def transform_query(state):
        print("---TRANSFORM QUERY---")
        better_question = question_rewriter.invoke({"question": state["question"]})
        print(f"---REWRITTEN: {better_question}---")
        return {"documents": state["documents"], "question": better_question}

    def decide_to_generate(state) -> Literal["transform_query", "generate"]:
        if not state["documents"]:
            print("---NO RELEVANT DOCS, TRANSFORM QUERY---")
            return "transform_query"
        print("---RELEVANT DOCS FOUND, GENERATE---")
        return "generate"

    def grade_generation(state) -> Literal["not supported", "useful", "not useful"]:
        print("---CHECK HALLUCINATION---")
        score = hallucination_grader.invoke(
            {"documents": state["documents"], "generation": state["generation"]}
        )
        if score.binary_score == "yes":
            print("---GROUNDED, CHECK ANSWER---")
            score = answer_grader.invoke(
                {"question": state["question"], "generation": state["generation"]}
            )
            if score.binary_score == "yes":
                print("---ANSWER IS USEFUL---")
                return "useful"
            print("---ANSWER NOT USEFUL---")
            return "not useful"
        print("---HALLUCINATION DETECTED, RE-GENERATE---")
        return "not supported"

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"transform_query": "transform_query", "generate": "generate"},
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_conditional_edges(
        "generate",
        grade_generation,
        {"not supported": "generate", "useful": END, "not useful": "transform_query"},
    )

    return workflow.compile()


if __name__ == "__main__":
    app = build_app()
    question = "Explain how the different types of agent memory work?"
    result = app.invoke({"question": question, "generation": "", "documents": []})
    print(f"\nQuestion: {question}")
    print(f"Answer: {result['generation']}")
