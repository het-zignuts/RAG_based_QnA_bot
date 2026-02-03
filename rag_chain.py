from app.prompt.prompt import PROMPT
from app.llm.llm import get_llm
from langchain_core.output_parsers import PydanticOutputParser
from app.schemas.responses import AssistantResponse
import json
from vector_db import *
from retriever import *

def generate_answer(context: str, question: str) -> str:
    """
    This functions creates a LangChain and returns the response genrated by passing the query along with the context to the chain.
    """
    if context is None:
        return "No matching information identified. Please upload relevant documents."

    llm=get_llm() # get the LLM instance
    prompt=PROMPT # a reusable prompt template
    chain= prompt | llm  # creating the LangChain
    response=chain.invoke({"context": context, "question": question}) # invoke the chain with the context and query values passed which will be substituted into the prompt before passing to LLM.
    return response.model_dump() 


def run_rag(query: str):
    vector_db=load_vectordb('company_docs')
    context=retrieve_context(vector_db, query)
    response=generate_answer(context, question)
    return response
