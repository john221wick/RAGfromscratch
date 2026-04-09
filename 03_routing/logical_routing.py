"""
Logical Routing — uses LLM structured output (function calling) to classify
which data source a question should route to (python_docs, js_docs, golang_docs).
"""

import os
from dotenv import load_dotenv

os.environ["LANGCHAIN_TRACING_V2"] = "false"
load_dotenv()

from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_cerebras import ChatCerebras
from langchain_core.runnables import RunnableLambda

MODEL = "qwen-3-235b-a22b-instruct-2507"


class RouteQuery(BaseModel):
    datasource: Literal["python_docs", "js_docs", "golang_docs"] = Field(
        ...,
        description="Given a user question choose which datasource would be most relevant for answering their question",
    )


def choose_route(result):
    if "python_docs" in result.datasource.lower():
        return "chain for python_docs"
    elif "js_docs" in result.datasource.lower():
        return "chain for js_docs"
    else:
        return "chain for golang_docs"


if __name__ == "__main__":
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert at routing a user question to the appropriate data source.
Based on the programming language the question is referring to, route it to the relevant data source.""",
            ),
            ("human", "{question}"),
        ]
    )

    llm = ChatCerebras(model=MODEL, temperature=0)
    router = prompt | llm.with_structured_output(RouteQuery)
    full_chain = router | RunnableLambda(choose_route)

    question = """Why doesn't the following code work:

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(["human", "speak in {language}"])
prompt.invoke("french")
"""
    print(full_chain.invoke({"question": question}))
