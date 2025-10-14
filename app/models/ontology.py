from pydantic import BaseModel
from typing import List, Dict, Optional

class Entity(BaseModel):
    entity_id: str
    name: str
    type: str
    embedding_id: Optional[str]
    properties: Dict

class Relationship(BaseModel):
    from_id: str
    to_id: str
    predicate: str
    properties: Dict

class Ontology(BaseModel):
    ontology_id: str
    entities: List[Entity]
    relationships: List[Relationship]
