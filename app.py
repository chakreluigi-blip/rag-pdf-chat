import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from ingest import ingest_pdfs
from rag import answer

st.set_page_config(page_title="RAG PDF Chat", page_icon="📄")
st.title("📄 Chat with your PDFs (RAG)")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Upload PDFs")
    files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Ingest") and files:
        os.makedirs("uploads", exist_ok=True)
        paths = []
        for f in files:
            p = os.path.join("uploads", f.name)
            with open(p, "wb") as out:
                out.write(f.getbuffer())
            paths.append(p)
        with st.spinner("Embedding documents..."):
            n = ingest_pdfs(paths)
        st.success(f"Ingested {n} chunks from {len(paths)} PDF(s).")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about your PDFs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                ans, results = answer(prompt)
            except Exception as e:
                ans, results = f"Error: {e}", []
        st.markdown(ans)
        if results:
            with st.expander("Sources"):
                for doc, score in results:
                    st.write(f"**{doc.metadata.get('source')}** (page {doc.metadata.get('page')}, score {score:.3f})")
                    st.caption(doc.page_content[:300] + "...")

    st.session_state.messages.append({"role": "assistant", "content": ans})