from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Any, AsyncGenerator
import json
import asyncio
from app.services.ontology_service import OntologyService
from app.config import mongo_db, neo4j_driver, settings
import logging

logger = logging.getLogger("ontology_editor")
router = APIRouter()

# Pydantic models for request/response
class OntologyRefinementRequest(BaseModel):
    ontology_id: str
    refinement_request: str
    preserve_existing: bool = True

class OntologyValidationRequest(BaseModel):
    ontology_id: str
    validate_completeness: bool = True
    validate_consistency: bool = True

class OntologyQueryRequest(BaseModel):
    ontology_id: str
    query: str
    query_type: str = "natural_language"  # natural_language, cypher, gremlin

class OntologyExportRequest(BaseModel):
    ontology_id: str
    format: str = "json"  # json, rdf, owl, neo4j_cypher

class EntityModificationRequest(BaseModel):
    ontology_id: str
    entity_id: str
    modifications: Dict[str, Any]

class RelationshipModificationRequest(BaseModel):
    ontology_id: str
    relationship_id: str
    modifications: Dict[str, Any]

class OntologyMergeRequest(BaseModel):
    source_ontology_id: str
    target_ontology_id: str
    merge_strategy: str = "intelligent"  # intelligent, manual, automatic

@router.get("/ontologies")
async def list_ontologies():
    """List all available ontologies"""
    try:
        ontologies = list(mongo_db.ontology.find({}, {"_id": 1, "doc_id": 1, "ontology.metadata": 1}))
        return {
            "ontologies": [
                {
                    "ontology_id": str(ent["_id"]),
                    "doc_id": ent.get("doc_id"),
                    "metadata": ent.get("ontology", {}).get("metadata", {}),
                    "created_at": ent.get("created_at")
                }
                for ent in ontologies
            ]
        }
    except Exception as e:
        logger.error(f"Failed to list ontologies: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list ontologies: {str(e)}")

@router.get("/ontologies/{ontology_id}")
async def get_ontology(ontology_id: str):
    """Get complete ontology by ID"""
    try:
        ontology_doc = mongo_db.ontology.find_one({"_id": ontology_id})
        if not ontology_doc:
            raise HTTPException(status_code=404, detail=f"Ontology {ontology_id} not found")
        
        return {
            "ontology_id": ontology_id,
            "ontology": ontology_doc["ontology"],
            "metadata": ontology_doc.get("metadata", {}),
            "created_at": ontology_doc.get("created_at"),
            "updated_at": ontology_doc.get("updated_at")
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get ontology {ontology_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get ontology: {str(e)}")

@router.post("/ontologies/{ontology_id}/refine")
async def refine_ontology(request: OntologyRefinementRequest):
    """Refine ontology using LLM based on user feedback"""
    try:
        result = await OntologyService.refine_ontology_with_llm(
            request.ontology_id, 
            request.refinement_request
        )
        return result
    except Exception as e:
        logger.error(f"Failed to refine ontology: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to refine ontology: {str(e)}")

@router.post("/ontologies/{ontology_id}/validate")
async def validate_ontology(request: OntologyValidationRequest):
    """Validate ontology quality using LLM"""
    try:
        result = await OntologyService.validate_ontology_with_llm(request.ontology_id)
        return result
    except Exception as e:
        logger.error(f"Failed to validate ontology: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to validate ontology: {str(e)}")

@router.post("/ontologies/{ontology_id}/query")
async def query_ontology(request: OntologyQueryRequest):
    """Query ontology using natural language, Cypher, or Gremlin"""
    try:
        ontology_doc = mongo_db.ontology.find_one({"_id": request.ontology_id})
        if not ontology_doc:
            raise HTTPException(status_code=404, detail=f"Ontology {request.ontology_id} not found")
        
        ontology = ontology_doc["ontology"]
        
        if request.query_type == "natural_language":
            # Use LLM to convert natural language to structured query
            result = await _process_natural_language_query(ontology, request.query)
        elif request.query_type == "cypher":
            # Execute Cypher query directly
            result = await _execute_cypher_query(request.query)
        elif request.query_type == "gremlin":
            # Execute Gremlin query (if Neptune is configured)
            result = await _execute_gremlin_query(request.query)
        else:
            raise HTTPException(status_code=400, detail="Invalid query type")
        
        return {
            "ontology_id": request.ontology_id,
            "query": request.query,
            "query_type": request.query_type,
            "results": result
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to query ontology: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to query ontology: {str(e)}")

@router.post("/ontologies/{ontology_id}/export")
async def export_ontology(request: OntologyExportRequest):
    """Export ontology in various formats"""
    try:
        ontology_doc = mongo_db.ontology.find_one({"_id": request.ontology_id})
        if not ontology_doc:
            raise HTTPException(status_code=404, detail=f"Ontology {request.ontology_id} not found")
        
        ontology = ontology_doc["ontology"]
        
        if request.format == "json":
            export_data = ontology
        elif request.format == "rdf":
            export_data = await _convert_to_rdf(ontology)
        elif request.format == "owl":
            export_data = await _convert_to_owl(ontology)
        elif request.format == "neo4j_cypher":
            export_data = await _generate_neo4j_cypher(ontology)
        else:
            raise HTTPException(status_code=400, detail="Invalid export format")
        
        return {
            "ontology_id": request.ontology_id,
            "format": request.format,
            "export_data": export_data
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to export ontology: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to export ontology: {str(e)}")

@router.post("/ontologies/{ontology_id}/entities/{entity_id}/modify")
async def modify_entity(request: EntityModificationRequest):
    """Modify specific entity in ontology"""
    try:
        ontology_doc = mongo_db.ontology.find_one({"_id": request.ontology_id})
        if not ontology_doc:
            raise HTTPException(status_code=404, detail=f"Ontology {request.ontology_id} not found")
        
        ontology = ontology_doc["ontology"]
        
        # Find and modify entity
        entity_found = False
        for entity in ontology.get("entities", []):
            if entity.get("entity_id") == request.entity_id:
                entity.update(request.modifications)
                entity_found = True
                break
        
        if not entity_found:
            raise HTTPException(status_code=404, detail=f"Entity {request.entity_id} not found")
        
        # Update ontology in database
        mongo_db.ontology.update_one(
            {"_id": request.ontology_id},
            {"$set": {"ontology": ontology, "updated_at": "now()"}}
        )
        
        # Update Neo4j graph
        await OntologyService._update_neo4j_ontology(request.ontology_id, ontology)
        
        return {
            "ontology_id": request.ontology_id,
            "entity_id": request.entity_id,
            "status": "entity_modified"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to modify entity: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to modify entity: {str(e)}")

@router.post("/ontologies/merge")
async def merge_ontologies(request: OntologyMergeRequest):
    """Merge two ontologies using intelligent LLM-based strategy"""
    try:
        source_doc = mongo_db.ontology.find_one({"_id": request.source_ontology_id})
        target_doc = mongo_db.ontology.find_one({"_id": request.target_ontology_id})
        
        if not source_doc or not target_doc:
            raise HTTPException(status_code=404, detail="One or both ontologies not found")
        
        source_ontology = source_doc["ontology"]
        target_ontology = target_doc["ontology"]
        
        if request.merge_strategy == "intelligent":
            merged_ontology = await _intelligent_ontology_merge(source_ontology, target_ontology)
        elif request.merge_strategy == "automatic":
            merged_ontology = await _automatic_ontology_merge(source_ontology, target_ontology)
        else:
            raise HTTPException(status_code=400, detail="Invalid merge strategy")
        
        # Save merged ontology
        merged_id = str(uuid4())
        mongo_db.ontology.insert_one({
            "_id": merged_id,
            "ontology": merged_ontology,
            "source_ontologies": [request.source_ontology_id, request.target_ontology_id],
            "merge_strategy": request.merge_strategy,
            "created_at": "now()"
        })
        
        return {
            "merged_ontology_id": merged_id,
            "source_ontology_id": request.source_ontology_id,
            "target_ontology_id": request.target_ontology_id,
            "merge_strategy": request.merge_strategy,
            "status": "ontologies_merged"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to merge ontologies: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to merge ontologies: {str(e)}")

@router.get("/ontologies/{ontology_id}/visualization")
async def get_ontology_visualization(ontology_id: str):
    """Get ontology data formatted for visualization (D3.js, Cytoscape, etc.)"""
    try:
        ontology_doc = mongo_db.ontology.find_one({"_id": ontology_id})
        if not ontology_doc:
            raise HTTPException(status_code=404, detail=f"Ontology {ontology_id} not found")
        
        ontology = ontology_doc["ontology"]
        
        # Format for visualization
        visualization_data = {
            "nodes": [
                {
                    "id": entity.get("entity_id", entity.get("name")),
                    "label": entity.get("name"),
                    "type": entity.get("type"),
                    "properties": entity.get("properties", {}),
                    "confidence": entity.get("confidence", 1.0)
                }
                for entity in ontology.get("entities", [])
            ],
            "edges": [
                {
                    "id": f"{rel.get('source')}_{rel.get('target')}_{rel.get('relation')}",
                    "source": rel.get("source"),
                    "target": rel.get("target"),
                    "label": rel.get("relation"),
                    "type": "relationship",
                    "properties": rel.get("properties", {}),
                    "confidence": rel.get("confidence", 1.0)
                }
                for rel in ontology.get("relationships", [])
            ] + [
                {
                    "id": f"{h.get('parent')}_{h.get('child')}_{h.get('relation_type')}",
                    "source": h.get("parent"),
                    "target": h.get("child"),
                    "label": h.get("relation_type"),
                    "type": "hierarchy",
                    "confidence": h.get("confidence", 1.0)
                }
                for h in ontology.get("hierarchies", [])
            ]
        }
        
        return {
            "ontology_id": ontology_id,
            "visualization_data": visualization_data
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get visualization data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get visualization data: {str(e)}")

# Helper functions
async def _process_natural_language_query(ontology: Dict[str, Any], query: str) -> Dict[str, Any]:
    """Process natural language query using LLM"""
    # This would use LLM to convert natural language to structured queries
    # For now, return a placeholder
    return {
        "interpreted_query": query,
        "query_type": "natural_language",
        "results": "LLM-based query processing not yet implemented"
    }

async def _execute_cypher_query(query: str) -> Dict[str, Any]:
    """Execute Cypher query on Neo4j"""
    try:
        with neo4j_driver.session() as session:
            result = session.run(query)
            # Convert Neo4j records to a list of dictionaries
            records = [record.data() for record in result]
            summary = result.consume()
            return {
                "query": query,
                "records": records,
                "summary": {
                    "counters": summary.counters.__dict__,
                    "result_available_after": summary.result_available_after,
                }
            }
    except Exception as e:
        logger.error(f"Cypher query execution failed: {e}", exc_info=True)
        # Re-raise to be caught by the main endpoint's error handler
        raise

async def _execute_gremlin_query(query: str) -> Dict[str, Any]:
    """Execute Gremlin query on Neptune"""
    if settings.GRAPH_DB_TYPE.lower() != "neptune":
        return {
            "query": query,
            "error": "Gremlin queries are only supported for Neptune. Current DB is "
            f"'{settings.GRAPH_DB_TYPE}'.",
        }
    try:
        # The graph_db interface will handle the execution
        from app.services.graph_database_interface import graph_db

        results = await graph_db.execute_gremlin(query)
        return {"query": query, "results": results}
    except Exception as e:
        logger.error(f"Gremlin query execution failed: {e}", exc_info=True)
        # Re-raise to be caught by the main endpoint's error handler
        raise

async def _convert_to_rdf(ontology: Dict[str, Any]) -> str:
    """Convert ontology to RDF format"""
    # This would convert the ontology to RDF/XML or Turtle format
    # For now, return a placeholder
    return "RDF conversion not yet implemented"

async def _convert_to_owl(ontology: Dict[str, Any]) -> str:
    """Convert ontology to OWL format"""
    # This would convert the ontology to OWL format
    # For now, return a placeholder
    return "OWL conversion not yet implemented"

async def _generate_neo4j_cypher(ontology: Dict[str, Any]) -> str:
    """Generate Neo4j Cypher statements from ontology"""
    # This would generate Cypher CREATE statements
    # For now, return a placeholder
    return "Cypher generation not yet implemented"

async def _intelligent_ontology_merge(source: Dict[str, Any], target: Dict[str, Any]) -> Dict[str, Any]:
    """Intelligent LLM-based ontology merging"""
    # This would use LLM to intelligently merge ontologies
    # For now, return a simple merge
    merged = {
        "entities": source.get("entities", []) + target.get("entities", []),
        "relationships": source.get("relationships", []) + target.get("relationships", []),
        "hierarchies": source.get("hierarchies", []) + target.get("hierarchies", []),
        "domain_concepts": source.get("domain_concepts", []) + target.get("domain_concepts", []),
        "metadata": {
            "domain": "merged",
            "complexity_score": 0.8,
            "entity_count": len(source.get("entities", [])) + len(target.get("entities", [])),
            "relationship_count": len(source.get("relationships", [])) + len(target.get("relationships", []))
        }
    }
    return merged

async def _automatic_ontology_merge(source: Dict[str, Any], target: Dict[str, Any]) -> Dict[str, Any]:
    """Automatic ontology merging without LLM"""
    # Simple automatic merge
    return await _intelligent_ontology_merge(source, target)
