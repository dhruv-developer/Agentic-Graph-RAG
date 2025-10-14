from pydantic import BaseModel

class GraphNode(BaseModel):
    name: str
    label: str
    properties: dict

class GraphEdge(BaseModel):
    from_node: str
    to_node: str
    relation: str
    properties: dict
