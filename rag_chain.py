from prompts import PROMPT
import json
from vector_db import *
from retriever import *
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from langchain_core.output_parsers import PydanticOutputParser
from schema import ResponseSchema

load_dotenv()

def generate_answer(context: str, question: str) -> str:
    """
    This functions creates a LangChain and returns the response genrated by passing the query along with the context to the chain.
    """
    if context is None:
        return "No matching information identified. Please upload relevant documents."

    llm= ChatGroq(
        model=os.getenv("MODEL", "llama-3.1-8b-instant"),
        temperature=0.0,  
        api_key=os.getenv("GROQ_API_KEY")
    )# get the LLM instance
    prompt=PROMPT # a reusable prompt template
    parser=PydanticOutputParser(pydantic_object=ResponseSchema)
    
    chain= prompt | llm | parser # creating the LangChain

    response=chain.invoke({"context": context, "question": question}) # invoke the chain with the context and query values passed which will be substituted into the prompt before passing to LLM.
    return response.model_dump() 


def run_rag(query: str):
    vector_db=load_vectordb('company_docs')
    context=retrieve_context(vector_db, query)
    response=generate_answer(context, query)
    return response
