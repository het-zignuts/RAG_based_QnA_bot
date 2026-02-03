from pydantic import BaseModel
from typing import List

class ResponseSchema(BaseModel):
    answer: str
    sources: List[str]