from pydantic import BaseModel
from typing import Dict, List

class VectorItem(BaseModel):
    id: str
    text: str
    embedding: List[float]
    meta: Dict
