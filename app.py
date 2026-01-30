import streamlit as st
from rag_chain import run_rag

st.title("RAG Q&A System")

question = st.text_input("Ask a question: ")

if question:
    answer, docs = run_rag(question)
    
    st.subheader("Answer")
    st.write(answer)
    
    st.subheader("Sources")
    for d in docs:
        st.write(d.metadata)
