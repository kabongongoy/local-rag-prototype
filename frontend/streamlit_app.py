# Minimal Streamlit UI: upload a doc in the sidebar, ask questions in the
# main panel. Talks to the FastAPI backend over HTTP — no direct access to
# Ollama or Chroma from here.
import os
from urllib.parse import quote

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Local RAG Demo", layout="wide")

with st.sidebar:
    st.header("Knowledge base")
    try:
        documents = requests.get(f"{BACKEND_URL}/documents", timeout=10).json()
    except requests.RequestException:
        documents = []

    if documents:
        st.caption("Already embedded — included in every query automatically:")
        for doc in documents:
            col_name, col_delete = st.columns([5, 1])
            col_name.write(f"📄 {doc['filename']} ({doc['chunks']} chunks)")
            if col_delete.button("🗑", key=f"delete_{doc['filename']}", help=f"Remove {doc['filename']}"):
                try:
                    resp = requests.delete(f"{BACKEND_URL}/documents/{quote(doc['filename'], safe='')}", timeout=30)
                    resp.raise_for_status()
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Delete failed: {exc}")
    else:
        st.caption("No documents ingested yet.")

    st.divider()
    st.header("Upload a document")
    uploaded_file = st.file_uploader("Choose a file", type=["txt", "md", "pdf", "docx"])
    st.caption("Large PDFs (100s of pages) can take several minutes to embed.")
    force = st.checkbox(
        "Re-embed even if already ingested",
        value=False,
        help="By default, re-uploading a file you've already ingested is skipped to save re-embedding time.",
    )
    if uploaded_file is not None and st.button("Ingest"):
        with st.spinner(f"Ingesting {uploaded_file.name}... this can take a while for large files"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ingest",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                    data={"force": str(force)},
                    timeout=1800,
                )
                resp.raise_for_status()
                data = resp.json()
                if data["skipped"]:
                    st.info(f"Already ingested — reusing {data['chunks_ingested']} existing chunk(s)")
                else:
                    st.success(f"Ingested {data['chunks_ingested']} chunk(s) from {data['filename']}")
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {exc}")

st.title("Local RAG Prototype")
st.caption("Ask a question grounded in the documents you've uploaded.")

question = st.text_input("Your question")
if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        try:
            resp = requests.post(
                f"{BACKEND_URL}/query",
                json={"question": question},
                timeout=300,
            )
            resp.raise_for_status()
            result = resp.json()
        except requests.RequestException as exc:
            st.error(f"Query failed: {exc}")
        else:
            st.subheader("Answer")
            st.write(result["answer"])

            if result["sources"]:
                st.subheader("Sources")
                for src in result["sources"]:
                    with st.expander(f"{src['source']} (chunk {src['chunk_id']})"):
                        st.write(src["text"])
