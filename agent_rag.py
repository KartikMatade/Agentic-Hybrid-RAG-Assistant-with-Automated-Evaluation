import operator
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from ingest import load_pdf, split_documents, build_vector_store, hybrid_search

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

class Scores(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)

class Grade(BaseModel):
    relevant: bool

judge = llm.with_structured_output(Scores, method="json_schema")
grader = llm.with_structured_output(Grade, method="json_schema")

class State(TypedDict):
    question: str
    history: str
    is_chat: bool
    search_query: str
    retries: int
    docs: list
    relevant: bool
    answer: str
    scores: dict
    steps: Annotated[list, operator.add]

def format_docs(docs):
    return "\n\n".join(
        f"[Source: {d.metadata['source']}, Page {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )

def build_agent(store, chunks):
    def route(state):
        prompt = f"""If the message is only a greeting or thanks, reply with only CHAT.
Otherwise rewrite it as a standalone question.
Use the history only to replace words like "it" or "those" with the topic's name.
Never add clause numbers that are not in the message.
Reply with only CHAT or the question.

History: {state.get("history", "")}
Message: {state["question"]}"""
        reply = llm.invoke(prompt).content.strip()
        if reply.upper() == "CHAT":
            return {"is_chat": True, "steps": ["Chat message, no search"]}
        return {"is_chat": False, "question": reply, "steps": [f"Understood as: {reply}"]}

    def chat(state):
        return {"answer": llm.invoke(f"Reply briefly to: {state['question']}").content}

    def retrieve(state):
        query = state.get("search_query", state["question"])
        docs = hybrid_search(store, chunks, query)
        return {"docs": docs, "steps": [f"Retrieved {len(docs)} chunks"]}

    def grade(state):
        prompt = f"""You are grading search results. Do NOT answer the question.
Set relevant to true if the context helps answer it, otherwise false.

Question: {state["question"]}

Context:
{format_docs(state["docs"])}"""
        relevant = grader.invoke(prompt).relevant
        verdict = "relevant" if relevant else "not relevant"
        return {"relevant": relevant, "steps": [f"Graded: {verdict}"]}

    def rewrite(state):
        prompt = f"""Rewrite this question as a short search query using different keywords.
Keep any clause numbers. Reply with only the query.

Question: {state["question"]}"""
        query = llm.invoke(prompt).content.strip()
        return {"search_query": query, "retries": state.get("retries", 0) + 1,
                "steps": [f"Rewrote query: {query}"]}

    def generate(state):
        prompt = f"""Answer using only the context below.
Cite sources like [Source: file.pdf, Page 1].
If the answer is not in the context, say "Not found in the documents."

Context:
{format_docs(state["docs"])}

Question: {state["question"]}"""
        return {"answer": llm.invoke(prompt).content}

    def evaluate(state):
        prompt = f"""Score the answer from 1 (poor) to 5 (excellent).
faithfulness: is every claim supported by the context?
relevance: does it directly answer the question?

Context:
{format_docs(state["docs"])}

Question: {state["question"]}
Answer: {state["answer"]}"""
        return {"scores": judge.invoke(prompt).model_dump()}

    def not_found(state):
        return {"answer": "Not found in the documents."}

    def pick_route(state):
        return "chat" if state["is_chat"] else "retrieve"

    def decide(state):
        if state["relevant"]:
            return "generate"
        if state.get("retries", 0) < 1:
            return "rewrite"
        return "not_found"

    graph = StateGraph(State)
    for node in [route, chat, retrieve, grade, rewrite, generate, evaluate, not_found]:
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", pick_route)
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", decide)
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "evaluate")
    for last in ["chat", "evaluate", "not_found"]:
        graph.add_edge(last, END)
    return graph.compile()