from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException
from pydantic import BaseModel
from groq import RateLimitError
from agent_rag import build_agent
from ingest import load_pdf, split_documents, build_vector_store

app = FastAPI()
current = {}

def index_pdf(path):
    chunks = split_documents(load_pdf(path))
    if not chunks:
        raise HTTPException(400, "No text found in this PDF")
    current["agent"] = build_agent(build_vector_store(chunks), chunks)
    current["chunks"] = len(chunks)

if Path("sample.pdf").exists():
    index_pdf("sample.pdf")
class Question(BaseModel):
    question: str
    history: str = ""

@app.get("/health")
def health():
    return {"status": "ok", "chunks": current.get("chunks", 0)}

@app.post("/upload")
def upload(file: UploadFile):
    folder = Path("uploads")
    folder.mkdir(exist_ok=True)
    path = folder / Path(file.filename).name
    path.write_bytes(file.file.read())
    index_pdf(str(path))
    return {"file": path.name, "chunks": current["chunks"]}

@app.post("/ask")
def ask(body: Question):
    if "agent" not in current:
        raise HTTPException(400, "Upload a PDF first")
    try:
        result = current["agent"].invoke({"question": body.question, "history": body.history})
    except RateLimitError:
        raise HTTPException(429, "AI limit reached, try again later")
    scores = result.get("scores")
    docs = result["docs"] if scores else []
    pages = sorted({d.metadata["page"] for d in docs})
    return {"answer": result["answer"], "citations": pages,
            "agent_steps": result["steps"], "eval_scores": scores}