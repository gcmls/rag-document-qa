"""
app.py  –  Streamlit UI for the RAG Document Q&A assistant.
Run with:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.chain import answer
from src.ingestion import get_collection, ingest_documents

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="🔍",
    layout="centered",
)

st.title("RAG Document Q&A")
st.caption(
    "Upload PDF or text documents, then ask questions. "
    "Answers are grounded in your documents — no hallucination."
)

# ── sidebar: document ingestion ───────────────────────────────────────────────
with st.sidebar:
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDFs or .txt files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Ingest documents", type="primary"):
        tmp_dir = Path("tmp_uploads")
        tmp_dir.mkdir(exist_ok=True)

        saved_paths: list[Path] = []
        for uf in uploaded_files:
            dest = tmp_dir / uf.name
            dest.write_bytes(uf.read())
            saved_paths.append(dest)

        with st.spinner("Chunking and embedding…"):
            n = ingest_documents(saved_paths)

        st.success(f"Ingested {len(saved_paths)} file(s) → {n} chunks stored.")

    # Show current store stats
    try:
        count = get_collection().count()
        st.metric("Chunks in store", count)
    except Exception:
        st.metric("Chunks in store", 0)

    st.divider()
    st.markdown(
        "**Stack:** Python · LangChain · ChromaDB · Anthropic API · Streamlit"
    )
    st.markdown("[GitHub](https://github.com/guilherme-simoes/rag-document-qa)")

# ── main: chat interface ───────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages: list[dict] = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + " · ".join(msg["sources"]))

# Query input
if query := st.chat_input("Ask a question about your documents…"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Run RAG pipeline
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            try:
                response = answer(query)
                st.markdown(response.answer)
                if response.sources:
                    st.caption("Sources: " + " · ".join(response.sources))
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                })
            except RuntimeError as e:
                error_msg = str(e)
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {error_msg}",
                    "sources": [],
                })
