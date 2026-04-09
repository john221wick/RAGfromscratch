"""
CRAG (Corrective RAG) — self-evaluates retrieval quality using LangGraph.
Grades each document for relevance. If docs are irrelevant, falls back to web search (Tavily).

Requires: TAVILY_API_KEY env var
Ref: https://github.com/langchain-ai/langgraph/blob/main/examples/rag/langgraph_crag.ipynb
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
from langchain_core.documents import Document
from langchain_cerebras import ChatCerebras
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from typing import TypedDict

MODEL = "qwen-3-235b-a22b-instruct-2507"


class GradeDocuments(BaseModel):
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


class GraphState(TypedDict):
    question: str
    generation: str
    web_search: str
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
        documents=splits, embedding=embed, collection_name="crag"
    ).as_retriever()
    llm = ChatCerebras(model=MODEL, temperature=0)

    grade_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a grader assessing relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
Give a binary score 'yes' or 'no'.""",
            ),
            (
                "human",
                "Retrieved document: \n\n {document} \n\n User question: {question}",
            ),
        ]
    )
    retrieval_grader = grade_prompt | llm.with_structured_output(GradeDocuments)

    def retrieve(state):
        return {
            "documents": retriever.invoke(state["question"]),
            "question": state["question"],
        }

    def grade_documents(state):
        filtered_docs = []
        web_search = "No"
        for d in state["documents"]:
            score = retrieval_grader.invoke(
                {"question": state["question"], "document": d.page_content}
            )
            if score.binary_score == "yes":
                filtered_docs.append(d)
            else:
                web_search = "Yes"
        return {
            "documents": filtered_docs,
            "question": state["question"],
            "web_search": web_search,
        }

    def decide_to_generate(state):
        return "websearch" if state["web_search"] == "Yes" else "generate"

    def web_search(state):
        from langchain_community.tools.tavily_search import TavilySearchResults

        search_docs = TavilySearchResults(k=3).invoke({"query": state["question"]})
        web_results = "\n".join([d["content"] for d in search_docs])
        state["documents"].append(Document(page_content=web_results))
        return {"documents": state["documents"], "question": state["question"]}

    def generate(state):
        generation = llm.invoke(
            f"Context: {[doc.page_content for doc in state['documents']]}\n\nQuestion: {state['question']}"
        ).content
        return {
            "documents": state["documents"],
            "question": state["question"],
            "generation": generation,
        }

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("web_search_node", web_search)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"websearch": "web_search_node", "generate": "generate"},
    )
    workflow.add_edge("web_search_node", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


if __name__ == "__main__":
    app = build_app()
    question = "What is task decomposition for LLM agents?"
    result = app.invoke({"question": question})
    print(result["generation"])
