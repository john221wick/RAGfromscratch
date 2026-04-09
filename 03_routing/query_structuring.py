"""
Query Structuring — convert natural language into a structured query with metadata filters
(e.g., date ranges, view counts) for more precise retrieval from a vector store.
"""

import os
from dotenv import load_dotenv

os.environ["LANGCHAIN_TRACING_V2"] = "false"
load_dotenv()

import datetime
from typing import Literal, Optional
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_cerebras import ChatCerebras

MODEL = "qwen-3-235b-a22b-instruct-2507"


class TutorialSearch(BaseModel):
    content_search: str = Field(
        ..., description="Similarity search query applied to video transcripts."
    )
    title_search: str = Field(
        ...,
        description="Alternate version of the content search query to apply to video titles. Should be succinct and only include key words.",
    )
    min_view_count: Optional[int] = Field(
        None, description="Minimum view count filter, inclusive."
    )
    max_view_count: Optional[int] = Field(
        None, description="Maximum view count filter, exclusive."
    )
    earliest_publish_date: Optional[datetime.date] = Field(
        None, description="Earliest publish date filter, inclusive."
    )
    latest_publish_date: Optional[datetime.date] = Field(
        None, description="Latest publish date filter, exclusive."
    )
    min_length_sec: Optional[int] = Field(
        None, description="Minimum video length in seconds, inclusive."
    )
    max_length_sec: Optional[int] = Field(
        None, description="Maximum video length in seconds, exclusive."
    )


if __name__ == "__main__":
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert at converting user questions into database queries. \
You have access to a database of tutorial videos about a software library for building LLM-powered applications. \
Given a question, return a database query optimized to retrieve the most relevant results.

If there are acronyms or words you are not familiar with, do not try to rephrase them.""",
            ),
            ("human", "{question}"),
        ]
    )

    llm = ChatCerebras(model=MODEL, temperature=0)
    query_analyzer = prompt | llm.with_structured_output(TutorialSearch)

    result = query_analyzer.invoke({"question": "rag from scratch"})
    print(result.model_dump_json(indent=2))
