from ingest import load_pdf, split_documents, build_vector_store, hybrid_search

chunks = split_documents(load_pdf("sample.pdf"))
store = build_vector_store(chunks)

for question in [
    "What does clause 7.2 require about competence?",
    "What documented information is required by clause 7.5?",
    "What must a management review consider?",
]:
    print("\n=====", question)
    for doc in hybrid_search(store, chunks, question):
        print("Page", doc.metadata["page"], repr(doc.page_content[:150]))