from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
import re
from rank_bm25 import BM25Okapi

def load_pdf(path):
    reader = PdfReader(path)
    documents=[]

    for page_number, page in enumerate(reader.pages,start=1):
        text =clean_text (page.extract_text())
        doc= Document(
            page_content=text,
            metadata={"source":path,"page":page_number}
        )
        documents.append(doc)
    return documents

HEADING = re.compile(r"^\d+(?:\.\d+)+\s+[A-Z].*", re.MULTILINE)
def clean_text(text):
    text=re.sub(r"--[`,\-]{10,}","",text)
    text=text.replace("ISO/IEC 27001:2022(E)","")
    return text.strip()
def split_documents(documents):
    splitter= RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )
    chunks=[]
    heading=""
    for chunk in splitter.split_documents(documents):
        text=chunk.page_content
        if"....." in text:
            continue
        if heading and not HEADING.match(text):
            chunk.page_content = f"[Section:{heading}]\n{text}"
        found =HEADING.findall(text)
        if found:
            heading=found[-1]
        chunks.append(chunk)        
    return chunks

class LocalEmbeddings(Embeddings):
    def __init__(self):
        self.model =TextEmbedding("BAAI/bge-small-en-v1.5")

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model.embed(texts, batch_size=16)]

    def embed_query(self,text):
        return list(self.model.query_embed(text))[0].tolist()

def build_vector_store(chunks):
    embeddings= LocalEmbeddings()
    Chroma(persist_directory="chroma_db", embedding_function=embeddings).delete_collection()
    ids= [f"{chunk.metadata['source']}-{i}" for i, chunk in enumerate(chunks)]
    return Chroma.from_documents(
        chunks,embeddings,ids=ids, persist_directory="chroma_db"
    )   

STOP_WORDS = {
    "what","does","do","is","are","the","a","an",
    "of","to","how","should","be","in","and"
}

def tokenize(text):
    words= re.findall(r"\w+(?:\.\w+)*",text.lower())
    return [w for w in words if w not in STOP_WORDS]

def keyword_search(chunks,query,k=3):
    bm25 = BM25Okapi([tokenize(c.page_content)for c in chunks])
    scores = bm25.get_scores(tokenize(query))
    best = sorted(range(len(chunks)),key=lambda i: scores[i],reverse=True)[:k] 
    return [chunks[i] for i in best]

def hybrid_search(store, chunks, query, k=6):
    vector_results = store.similarity_search(query, k=10)
    keyword_results = keyword_search(chunks, query, k=10)

    scores = {}
    found = {}
    for results, weight in [(vector_results, 0.6), (keyword_results, 0.4)]:
        for rank, doc in enumerate(results, start=1):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + weight / (60 + rank)
            found[key] = doc

    for number in re.findall(r"\d+(?:\.\d+)+", query):
        pattern = rf"^(\[Section:\s*)?{re.escape(number)}(\.\d+)*\s"
        for chunk in chunks:
            if re.search(pattern, chunk.page_content, re.MULTILINE):
                key = chunk.page_content
                scores[key] = scores.get(key, 0) + 1
                found[key] = chunk
                

    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [found[key] for key in best]

if __name__=="__main__":
    chunks=split_documents(load_pdf("sample.pdf"))
    store=build_vector_store(chunks)
    for doc in hybrid_search(store,chunks,"What does clause 6.1.2 require?"):
        print("\n--- Page",doc.metadata["page"],"---")
        print(doc.page_content[:200])

    query="What does clause 6.1.2 require?"
    print("\n Vector pages:",[d.metadata["page"] for d in store.similarity_search(query,k=10)])
    print("Keyword pages:",[d.metadata["page"] for d in keyword_search(chunks,query, k=10)])
    print("\n==== PAGE 10 CHUNKS ====")
    for c in chunks:
        if c.metadata["page"]==10:
            print(repr(c.page_content[:90]))