import os
import requests
import streamlit as st

try:
    API = st.secrets["API_URL"]
except Exception:
    API = os.getenv("API_URL", "http://127.0.0.1:8000")

API = API.rstrip("/")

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