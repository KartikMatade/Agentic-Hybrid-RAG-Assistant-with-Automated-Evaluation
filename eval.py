import json
import time
from agent_rag import build_agent
from ingest import load_pdf, split_documents, build_vector_store

chunks = split_documents(load_pdf("sample.pdf"))
agent = build_agent(build_vector_store(chunks), chunks)

with open("questions.json") as file:
    questions = json.load(file)

faith, relev, times = [], [], []

for question in questions:
    start = time.time()
    result = agent.invoke({"question": question, "history": ""})
    seconds = time.time() - start
    times.append(seconds)

    scores = result.get("scores")
    if scores:
        faith.append(scores["faithfulness"])
        relev.append(scores["relevance"])

    print(question, "->", scores or "Not scored", f"({seconds:.1f}s)")
    time.sleep(20)

print("\nAnswered:", len(faith), "of", len(questions))
if faith:
    print("Avg faithfulness:", round(sum(faith) / len(faith), 2))
    print("Avg relevance:", round(sum(relev) / len(relev), 2))
print("Avg latency:", round(sum(times) / len(times), 1), "seconds")