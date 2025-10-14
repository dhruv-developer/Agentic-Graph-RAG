def ontology_extraction_prompt(text: str):
    return f"""
Extract entities, relationships, and properties from the following document.
Return the output in deterministic JSON format with entities, relationships, and properties.
Document:
{text}
"""
