# Agentic Hybrid RAG Assistant

Ask questions about a PDF and get answers with page citations.

**Live demo:**https://agentic-hybrid-rag-assistant-with-automated-evaluationgit-ls5c.streamlit.app/

## Features
- Hybrid search (vector + BM25) with Reciprocal Rank Fusion
- LangGraph agent: routing, relevance grading, one retry
- LLM-as-a-judge scores for faithfulness and relevance
- FastAPI backend and Streamlit UI

## Flow
```mermaid
graph TD
  A[Question] --> B{Router}
  B -->|greeting| C[Chat]
  B -->|question| D[Hybrid search]
  D --> E{Relevant?}
  E -->|yes| F[Answer] --> G[Evaluate]
  E -->|no, first time| H[Rewrite query] --> D
  E -->|no, again| I[Not found]
```


## Run locally
1. `pip install -r requirements.txt`
2. Create `.streamlit/secrets.toml` with `GROQ_API_KEY = "your_key"`
3. `streamlit run app.py` (it starts the API too)

## Evaluation
First run (10 questions): 6 of 9 answerable questions answered,
1 unanswerable question correctly refused, average latency 4.7 s.
Cause of false refusals: the grader answered instead of grading (now fixed).
Full re-run pending.

## Limitations
- Best with numbered headings; may miss context from earlier pages
- Cannot read scanned pages
- One shared document for all users
- Judge scores are estimates and can miss incomplete answers
