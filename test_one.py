from agent_rag import build_agent
from ingest import load_pdf, split_documents, build_vector_store

chunks = split_documents(load_pdf("sample.pdf"))
agent = build_agent(build_vector_store(chunks), chunks)

result = agent.invoke({"question": "What must a management review consider?", "history": ""})
print(result["answer"])