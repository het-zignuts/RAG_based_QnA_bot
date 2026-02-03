import streamlit as st
import os
from rag_chain import run_rag
from ingestion import ingest_pdf

st.set_page_config(page_title="RAG Q&A System", layout="centered")
st.title("RAG Q&A System")

UPLOAD_DIR="uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.subheader("Upload PDF (Ingestion)")

uploaded_file=st.file_uploader(
    "Upload a PDF document",
    type=["pdf"],
    accept_multiple_files=False
)

if uploaded_file:
    file_path=os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())
    with st.spinner("Processing and ingesting document..."):
        ingest_pdf(file_path)
    st.success(f"`{uploaded_file.name}` ingested successfully!")

st.divider()
st.subheader("Ask a Question")
question=st.text_input("Enter your question:")

if question:
    with st.spinner("Searching knowledge base..."):
        answer=run_rag(question)
    st.subheader("Answer")
    st.write(response["answer"])

    st.subheader("Sources")
    for doc in response["sources"]:
        st.write(doc)
