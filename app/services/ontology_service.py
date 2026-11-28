from app.utils.llm_json import loads_llm
# # -------------------------------
# # Utility functions
# # -------------------------------

# def clean_text(text: str) -> str:
#     """Basic cleaning: remove multiple spaces, newlines, special chars"""
#     text = re.sub(r"\s+", " ", text)
#     text = re.sub(r"[^\w\s.,]", "", text)
#     return text.strip()

# def deduplicate_entities(entities: List[str]) -> List[str]:
#     """Simple entity deduplication using lowercase + set"""
#     seen = set()
#     unique_entities = []
#     for e in entities:
#         key = e.lower()
#         if key not in seen:
#             seen.add(key)
#             unique_entities.append(e)
#     return unique_entities

# # -------------------------------
# # Ontology Service
# # -------------------------------

# class OntologyService:
    
#     @staticmethod
#     async def generate_ontology(text: str) -> Dict:
#         """
#         Uses LLaMA via GROQ to extract:
#         - Entities
#         - Relationships
#         - Hierarchies
#         Stores ontology in Neo4j and MongoDB
#         """
#         if not text.strip():
#             raise ValueError("Empty text provided for ontology generation")

#         # Clean text
#         cleaned_text = clean_text(text)

#         # Step 1️⃣: LLM prompts for ontology extraction
#         prompt = f"""
#         Extract ontology from the following text. 
#         Return JSON with:
#         {{
#             "entities": ["list of entities"],
#             "relationships": [{"source": "entity", "target": "entity", "relation": "relation"}],
#             "hierarchies": [{"parent": "entity", "child": "entity"}]
#         }}
#         Text:
#         {cleaned_text}
#         """

#         try:
#             response = client.chat.completions.create(
#                 messages=[{"role": "user", "content": prompt}],
#                 model="llama-3.3-70b-versatile"
#             )
#             ontology = response.choices[0].message.content
#         except Exception as e:
#             raise Exception(f"GROQ LLaMA request failed: {str(e)}")

#         # Step 2️⃣: Parse JSON safely
#         import json
#         try:
#             ontology_json = json.loads(ontology)
#         except Exception as e:
#             raise Exception(f"Failed to parse LLM ontology JSON: {str(e)}")

#         # Step 3️⃣: Deduplicate entities
#         ontology_json["entities"] = deduplicate_entities(ontology_json.get("entities", []))

#         # Step 4️⃣: Store in MongoDB
#         ontology_id = str(uuid4())
#         try:
#             mongo_db.ontologies.insert_one({"_id": ontology_id, "ontology": ontology_json})
#         except Exception as e:
#             raise Exception(f"MongoDB insert error: {str(e)}")

#         # Step 5️⃣: Store in Neo4j
#         try:
#             with neo4j_driver.session() as session:
#                 # Create entities
#                 for entity in ontology_json.get("entities", []):
#                     session.run(
#                         "MERGE (e:Entity {name: $name}) RETURN e",
#                         name=entity
#                     )

#                 # Create relationships
#                 for rel in ontology_json.get("relationships", []):
#                     session.run(
#                         """
#                         MATCH (a:Entity {name:$source}), (b:Entity {name:$target})
#                         MERGE (a)-[r:RELATED {type:$relation}]->(b)
#                         """,
#                         source=rel.get("source"),
#                         target=rel.get("target"),
#                         relation=rel.get("relation", "related")
#                     )

#                 # Create hierarchies
#                 for h in ontology_json.get("hierarchies", []):
#                     session.run(
#                         """
#                         MATCH (p:Entity {name:$parent}), (c:Entity {name:$child})
#                         MERGE (c)-[:IS_CHILD_OF]->(p)
#                         """,
#                         parent=h.get("parent"),
#                         child=h.get("child")
#                     )
#         except Exception as e:
#             raise Exception(f"Neo4j insert error: {str(e)}")

#         return {"ontology_id": ontology_id, "ontology": ontology_json, "status": "success"}
import json
import hashlib
from json_repair import repair_json
from uuid import uuid4
from typing import List, Dict, Optional, Any
from groq import Groq
from openai import OpenAI
from neo4j import GraphDatabase
from rank_bm25 import BM25Okapi
from app.config import mongo_db, neo4j_driver, settings
from app.services.entity_resolution import resolve_and_merge_entities
from app.utils.bloom_filter import BloomFilter
import logging

logger = logging.getLogger("ontology_service")
logger.setLevel(logging.INFO)

# --------------------------
# ✅ Initialize LLM clients
# --------------------------
groq_client = Groq(api_key=settings.GROQ_API_KEY) if settings.GROQ_API_KEY else None
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None

# --------------------------
# ✅ Bloom filter for entity deduplication
# --------------------------
bloom_filter = BloomFilter(size=100_000, hash_count=5)


class OntologyService:
    @staticmethod
    async def generate_ontology(doc_id: str, text: str, domain: Optional[str] = None) -> Dict[str, Any]:
        """
        Enhanced LLM-powered ontology generation with domain-specific knowledge
        """
        try:
            # --------------------------
            # 1️⃣ Enhanced LLM prompt with domain context
            # --------------------------
            domain_context = f" in the {domain} domain" if domain else ""
            
            prompt = f"""
            You are an expert ontology builder with deep knowledge of knowledge graph construction{domain_context}.
            
            Analyze the following document and extract a comprehensive ontology including:
            
            1. ENTITIES: Identify all meaningful entities with their types and properties
            2. RELATIONSHIPS: Extract semantic relationships between entities
            3. HIERARCHIES: Identify taxonomic and partonomic relationships
            4. PROPERTIES: Extract attributes and characteristics of entities
            5. DOMAIN_CONCEPTS: Identify domain-specific concepts and terminology
            
            Return a structured JSON with this exact format:
            {{
              "entities": [
                {{
                  "name": "Entity Name",
                  "type": "EntityType",
                  "properties": {{"key": "value"}},
                  "confidence": 0.95,
                  "mentions": ["text snippets where mentioned"]
                }}
              ],
              "relationships": [
                {{
                  "source": "Entity Name",
                  "target": "Entity Name", 
                  "relation": "relationship_type",
                  "properties": {{"key": "value"}},
                  "confidence": 0.90
                }}
              ],
              "hierarchies": [
                {{
                  "parent": "Parent Entity",
                  "child": "Child Entity",
                  "relation_type": "is_a|part_of|instance_of",
                  "confidence": 0.85
                }}
              ],
              "domain_concepts": [
                {{
                  "concept": "Concept Name",
                  "definition": "Brief definition",
                  "related_entities": ["Entity1", "Entity2"]
                }}
              ],
              "metadata": {{
                "domain": "{domain or 'general'}",
                "complexity_score": 0.75,
                "entity_count": 0,
                "relationship_count": 0
              }}
            }}

            Document:
            {text[:8000]}
            """

            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=4000
                )
                ontology_raw = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=4000
                )
                ontology_raw = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available. Please configure GROQ_API_KEY or OPENAI_API_KEY")

            # Parse JSON
            try:
                # Attempt to repair potentially malformed JSON from the LLM
                repaired_json_str = repair_json(ontology_raw)
                ontology_data = json.loads(repaired_json_str)
            except Exception as e:
                logger.error(f"Failed to parse or repair ontology JSON from LLM. Raw response: {ontology_raw}", exc_info=True)
                raise Exception(f"Invalid JSON response from LLM after repair attempt: {e}")
                
            # --------------------------
            # 2️⃣ Deduplicate via Bloom Filter
            # --------------------------
            unique_entities = []
            for entity in ontology_data.get("entities", []):
                name_hash = hashlib.sha256(entity["name"].encode()).hexdigest()
                if not bloom_filter.check(name_hash):
                    bloom_filter.add(name_hash)
                    unique_entities.append(entity)
            ontology_data["entities"] = unique_entities

            # --------------------------
            # 2️⃣a Entity Resolution via Qdrant + Neo4j
            # --------------------------
            entity_names = [e["name"] for e in ontology_data.get("entities", [])]
            resolved_entities = resolve_and_merge_entities(entity_names, doc_id=doc_id)

            # Map canonical_name back to ontology_data
            entity_map = {e["canonical_name"]: e for e in resolved_entities}

            # Replace entities with resolved canonical entities including entity_id
            ontology_data["entities"] = [
                {
                    "entity_id": e["entity_id"],
                    "name": e["canonical_name"],
                    "aliases": e["aliases"]
                } for e in resolved_entities
            ]

            # --------------------------
            # 3️⃣ Save ontology in MongoDB
            # --------------------------
            ontology_id = str(uuid4())
            mongo_db.ontology.insert_one({
                "_id": ontology_id,
                "doc_id": doc_id,
                "ontology": ontology_data
            })

            # --------------------------
            # 4️⃣ Create graph in Neo4j using canonical entity_ids
            # --------------------------
            with neo4j_driver.session() as session:
                # Entities
                for ent in ontology_data.get("entities", []):
                    session.run(
                        "MERGE (e:Entity {entity_id: $entity_id}) "
                        "SET e.name = $name, e.aliases = $aliases",
                        entity_id=ent["entity_id"],
                        name=ent["name"],
                        aliases=ent.get("aliases", [])
                    )

                # Relationships
                for rel in ontology_data.get("relationships", []):
                    source_name = rel.get("source")
                    target_name = rel.get("target")
                    # Map source/target to canonical entity_ids
                    source_id = entity_map.get(source_name, {}).get("entity_id")
                    target_id = entity_map.get(target_name, {}).get("entity_id")
                    if source_id and target_id:
                        # Sanitize relationship type to be valid for Cypher
                        rel_type = rel.get("relation", "RELATED_TO").upper().replace(" ", "_").replace("-", "_")
                        # Use dynamic relationship type
                        query = f"""
                            MATCH (a:Entity {{entity_id: $source_id}}), (b:Entity {{entity_id: $target_id}})
                            MERGE (a)-[r:`{rel_type}`]->(b)
                        """
                        session.run(query,
                                    source_id=source_id,
                                    target_id=target_id
                        )

            # --------------------------
            # 5️⃣ Build BM25 index
            # --------------------------
            words = text.split()
            bm25 = BM25Okapi([words])
            mongo_db.bm25.insert_one({
                "doc_id": doc_id,
                "terms": words,
                "scores": bm25.get_scores(words).tolist()
            })

            return {
                "ontology_id": ontology_id,
                "ontology": ontology_data,
                "status": "ontology_generated"
            }

        except Exception as e:
            logger.error(f"Ontology generation failed: {str(e)}")
            raise Exception(f"Ontology generation failed: {str(e)}")

    @staticmethod
    async def refine_ontology_with_llm(ontology_id: str, refinement_request: str) -> Dict[str, Any]:
        """
        Use LLM to refine and improve existing ontology based on user feedback
        """
        try:
            # Get existing ontology
            ontology_doc = mongo_db.ontology.find_one({"_id": ontology_id})
            if not ontology_doc:
                raise Exception(f"Ontology {ontology_id} not found")
            
            existing_ontology = ontology_doc["ontology"]
            
            prompt = f"""
            You are an expert ontology engineer. Below is an existing ontology and a refinement request.
            
            EXISTING ONTOLOGY:
            {json.dumps(existing_ontology, indent=2)}
            
            REFINEMENT REQUEST:
            {refinement_request}
            
            Please provide an improved version of the ontology that addresses the refinement request.
            Return the complete refined ontology in the same JSON format as the existing one.
            Make sure to:
            1. Preserve all valid existing entities and relationships
            2. Add new entities/relationships as requested
            3. Remove or modify entities/relationships as requested
            4. Maintain consistency and coherence
            5. Update metadata accordingly
            
            Return only the JSON, no additional text.
            """
            
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1
                )
                refined_ontology_raw = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1
                )
                refined_ontology_raw = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for refinement")
            
            # Parse refined ontology
            try:
                refined_ontology = loads_llm(refined_ontology_raw)
            except Exception as e:
                raise Exception(f"Failed to parse refined ontology JSON: {str(e)}")
            
            # Update ontology in database
            mongo_db.ontology.update_one(
                {"_id": ontology_id},
                {"$set": {"ontology": refined_ontology, "refined_at": "now()"}}
            )
            
            # Update Neo4j graph with refined ontology
            await OntologyService._update_neo4j_ontology(ontology_id, refined_ontology)
            
            return {
                "ontology_id": ontology_id,
                "refined_ontology": refined_ontology,
                "status": "ontology_refined"
            }
            
        except Exception as e:
            logger.error(f"Ontology refinement failed: {str(e)}")
            raise Exception(f"Ontology refinement failed: {str(e)}")

    @staticmethod
    async def validate_ontology_with_llm(ontology_id: str) -> Dict[str, Any]:
        """
        Use LLM to validate ontology quality and provide improvement suggestions
        """
        try:
            # Get existing ontology
            ontology_doc = mongo_db.ontology.find_one({"_id": ontology_id})
            if not ontology_doc:
                raise Exception(f"Ontology {ontology_id} not found")
            
            ontology = ontology_doc["ontology"]
            
            prompt = f"""
            You are an expert ontology validator. Analyze the following ontology and provide:
            
            1. QUALITY_SCORE: Overall quality score (0-100)
            2. ISSUES: List of specific issues found
            3. SUGGESTIONS: Improvement suggestions
            4. COMPLETENESS: Assessment of completeness
            5. CONSISTENCY: Assessment of internal consistency
            
            ONTOLOGY TO VALIDATE:
            {json.dumps(ontology, indent=2)}
            
            Return JSON in this format:
            {{
              "quality_score": 85,
              "issues": [
                {{"type": "missing_relationship", "description": "Entity X should have relationship with Y"}},
                {{"type": "inconsistent_naming", "description": "Entity names should follow consistent pattern"}}
              ],
              "suggestions": [
                {{"type": "add_entity", "description": "Consider adding entity Z", "confidence": 0.8}},
                {{"type": "add_relationship", "description": "Add relationship between A and B", "confidence": 0.9}}
              ],
              "completeness": {{
                "entity_coverage": 0.75,
                "relationship_coverage": 0.60,
                "hierarchy_coverage": 0.80
              }},
              "consistency": {{
                "naming_consistency": 0.90,
                "type_consistency": 0.85,
                "relationship_consistency": 0.80
              }}
            }}
            """
            
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1
                )
                validation_raw = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1
                )
                validation_raw = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for validation")
            
            # Parse validation results
            try:
                validation_results = loads_llm(validation_raw)
            except Exception as e:
                raise Exception(f"Failed to parse validation results JSON: {str(e)}")
            
            # Store validation results
            mongo_db.ontology_validations.insert_one({
                "ontology_id": ontology_id,
                "validation_results": validation_results,
                "validated_at": "now()"
            })
            
            return {
                "ontology_id": ontology_id,
                "validation_results": validation_results,
                "status": "ontology_validated"
            }
            
        except Exception as e:
            logger.error(f"Ontology validation failed: {str(e)}")
            raise Exception(f"Ontology validation failed: {str(e)}")

    @staticmethod
    async def _update_neo4j_ontology(ontology_id: str, ontology_data: Dict[str, Any]):
        """
        Update Neo4j graph with refined ontology data
        """
        try:
            with neo4j_driver.session() as session:
                # Clear existing ontology nodes and relationships
                session.run("MATCH (e:Entity) WHERE e.ontology_id = $ontology_id DETACH DELETE e", 
                           ontology_id=ontology_id)
                
                # Create new entities
                for entity in ontology_data.get("entities", []):
                    session.run(
                        "MERGE (e:Entity {entity_id: $entity_id, ontology_id: $ontology_id}) "
                        "SET e.name = $name, e.type = $type, e.properties = $properties, "
                        "e.confidence = $confidence, e.mentions = $mentions",
                        entity_id=entity.get("entity_id", str(uuid4())),
                        ontology_id=ontology_id,
                        name=entity.get("name"),
                        type=entity.get("type"),
                        properties=entity.get("properties", {}),
                        confidence=entity.get("confidence", 1.0),
                        mentions=entity.get("mentions", [])
                    )
                
                # Create relationships
                for rel in ontology_data.get("relationships", []):
                    session.run("""
                        MATCH (a:Entity {name: $source, ontology_id: $ontology_id}), 
                              (b:Entity {name: $target, ontology_id: $ontology_id})
                        MERGE (a)-[r:RELATION {type: $relation, ontology_id: $ontology_id}]->(b)
                        SET r.properties = $properties, r.confidence = $confidence
                    """,
                    source=rel.get("source"),
                    target=rel.get("target"),
                    relation=rel.get("relation"),
                    ontology_id=ontology_id,
                    properties=rel.get("properties", {}),
                    confidence=rel.get("confidence", 1.0)
                    )
                
                # Create hierarchies
                for hierarchy in ontology_data.get("hierarchies", []):
                    session.run("""
                        MATCH (p:Entity {name: $parent, ontology_id: $ontology_id}), 
                              (c:Entity {name: $child, ontology_id: $ontology_id})
                        MERGE (c)-[r:HIERARCHY {type: $relation_type, ontology_id: $ontology_id}]->(p)
                        SET r.confidence = $confidence
                    """,
                    parent=hierarchy.get("parent"),
                    child=hierarchy.get("child"),
                    relation_type=hierarchy.get("relation_type"),
                    ontology_id=ontology_id,
                    confidence=hierarchy.get("confidence", 1.0)
                    )
                    
        except Exception as e:
            logger.error(f"Failed to update Neo4j ontology: {str(e)}")
            raise Exception(f"Failed to update Neo4j ontology: {str(e)}")
