from langchain_groq import ChatGroq
from retriever import get_retriever
from prompts import PROMPT
from dotenv import load_dotenv
import os

load_dotenv()

def format_docs(docs):
    formatted = []
    for d in docs:
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "N/A")
        formatted.append(
            f"[{source}:{page}]\n{d.page_content}"
        )
    return "\n\n".join(formatted)

def run_rag(question):
    retriever = get_retriever()
    llm = ChatGroq(
        temperature=0.1,
        model=os.getenv("MODEL")
    )
    
    docs = retriever.invoke(question)
    for doc in docs:
        print("Chunk ID:", doc.metadata["id"])
        print(doc.page_content)
        print("-----")
    context = format_docs(docs)
    
    prompt = PROMPT.format(
        context=context,
        question=question
    )
    
    response = llm.invoke(prompt)
    return response.content, docs
