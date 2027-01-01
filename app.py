import os
import threading
import time
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

@st.cache_resource
def start_backend():
    if "GROQ_API_KEY" not in st.secrets:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit secrets")
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

    import uvicorn
    from api import app as api_app
    threading.Thread(target=uvicorn.run, args=(api_app,),
                     kwargs={"port": 8000}, daemon=True).start()

    for _ in range(60):
        try:
            requests.get(f"{API}/health", timeout=1)
            return
        except requests.RequestException:
            time.sleep(1)
    raise RuntimeError("Backend did not start. Check the app logs.")

start_backend()

if "history" not in st.session_state:
    st.session_state.history = ""

pdf = st.file_uploader("Upload a PDF", type="pdf")
if pdf and st.button("Index PDF"):
    r = requests.post(f"{API}/upload", files={"file": (pdf.name, pdf.getvalue())}, timeout=300)
    if r.ok:
        st.session_state.history = ""
        st.success(f"Indexed {r.json()['chunks']} chunks")
    else:
        st.error(f"Backend error {r.status_code}. Wait a minute, then index the PDF again.")
question = st.chat_input("Ask about your document")
if question:
    st.chat_message("user").write(question)
    with st.spinner("Thinking..."):
        r = requests.post(f"{API}/ask", timeout=120,
                          json={"question": question, "history": st.session_state.history})
    if r.ok:
        data = r.json()
        st.chat_message("assistant").write(data["answer"])

        scores = data["eval_scores"]
        if scores:
            left, right = st.columns(2)
            left.metric("Faithfulness", f"{scores['faithfulness']}/5")
            right.metric("Relevance", f"{scores['relevance']}/5")

        with st.expander("Agent trace and sources"):
            st.write(data["agent_steps"])
            st.write("Pages retrieved:", data["citations"])

        st.session_state.history += f"User: {question}\nAssistant: {data['answer'][:300]}\n"
    else:
          st.error(f"Backend error {r.status_code}. Wait a minute, then index the PDF again.")