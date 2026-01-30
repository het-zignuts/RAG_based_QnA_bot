from langchain_core.prompts import PromptTemplate

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a QnA assistant for company policies.

Rules:
- Use ONLY the provided context.
- Cite sources using [source:page]

Context:
{context}

Question:
{question}

Answer:
"""
)
