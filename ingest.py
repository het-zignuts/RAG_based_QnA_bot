from langchain.document_loaders import PyPDFLoader
from langchain.schema import Document
import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re

def load_document(file_path: str) -> str:
    """
    This function loades the PDF file from the path specified.
    """
    path=Path(file_path)
    if not path.exists():
        raise FileNotFoundError("Document not found")
    if path.suffix.lower()==".txt":
        return path.read_text(encoding="utf-8") # return the read file content if it is a text file
    elif path.suffix.lower()==".pdf": # if the file is in PDF format
        loader=PyPDFLoader(str(path)) # create loader instance with the file path
        pages=loader.load() # load the file content
        text="\n\n".join(page.page_content for page in pages) # concatenate the content pages into a single text blob
        return text 
    else:
        raise ValueError("Unsupported file type. Only .txt and .pdf are supported.")

def chunk_text(text: str):
    """
    This function creates chunks from the text extracted from the file.
    """
    # Splitter instance
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=500, # generally, a couple of paragraphs for semantic completeness
        chunk_overlap=100, # ensures across-the-chunk-boundry info not lost
        separators=["\n\n", "\n", ".", " ", ""] # seperating characters for chunking.
    )
    return splitter.split_text(text)

def normalize_text(text: str) -> str:
    """
    This function normalizes the text before chunkig to ensure clean etx boundries. 
    Ensures no extra spaces, line breaks, extra numberings (page no.s, index, title, etc.)
    """
    text = re.sub(r"\n{2,}", "\n\n", text) # convert multiple line breaks to paragraph sepearation
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text) # replace single newline character with white space 
    text = re.sub(r"\s+", " ", text) # replace multiple spaces, tabs, etc. with single space.
    #trim trailing and leading whitespaces before returning as normalized text
    return text.strip()

def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(chunks, embedding=embeddings, persist_directory="./chroma_db")
    vector_db.persist()

if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    create_vector_store(chunks)
    print("Ingestion successful...")
