from app.utils.llm_json import loads_llm
"""
Enhanced Entity Resolution + Deduplication Service.

Responsibilities:
- Advanced entity normalization and preprocessing
- Multi-modal entity matching (embedding + fuzzy + semantic)
- LLM-powered entity disambiguation and canonicalization
- Hierarchical entity resolution with type-aware matching
- Cross-document entity linking and consistency
- Performance optimization with caching and batch processing
- Quality metrics and confidence scoring
- Support for different entity types and domains
"""

import os
import math
import time
import logging
import asyncio
from typing import List, Dict, Optional, Tuple, Set, Any
from uuid import uuid4
from dataclasses import dataclass
from collections import defaultdict

from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from qdrant_client.http import models as q_models
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from app.config import qdrant_client, neo4j_driver, mongo_db, settings
from groq import Groq
from openai import OpenAI

logger = logging.getLogger("entity_resolution")
logger.setLevel(logging.INFO)

# LLM clients
groq_client = Groq(api_key=settings.GROQ_API_KEY) if settings.GROQ_API_KEY else None
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None

# Embedding model
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2", device=__import__('os').getenv('EMBED_DEVICE') or None)
EMBED_DIM = EMBED_MODEL.get_sentence_embedding_dimension()

# Qdrant collection names
ENTITY_COLLECTION = "entities"  # stores entity embeddings

# Enhanced thresholds
FUZZY_THRESHOLD = 85.0  # 0-100
EMBED_DIST_THRESHOLD = 0.2  # cosine distance threshold
SEMANTIC_THRESHOLD = 0.8  # semantic similarity threshold
NEAREST_K = 10  # number of nearest neighbors to consider
CONFIDENCE_THRESHOLD = 0.7  # minimum confidence for automatic resolution

@dataclass
class EntityCandidate:
    """Represents a candidate entity for resolution"""
    entity_id: str
    name: str
    entity_type: str
    aliases: List[str]
    embedding: List[float]
    confidence: float
    source: str  # 'existing', 'new', 'merged'
    metadata: Dict[str, Any]

@dataclass
class ResolutionResult:
    """Result of entity resolution process"""
    canonical_entity: EntityCandidate
    resolution_method: str  # 'exact_match', 'fuzzy_match', 'embedding_match', 'llm_disambiguation', 'new_entity'
    confidence: float
    reasoning: str
    merged_entities: List[str]
    processing_time: float

class EnhancedEntityResolver:
    """Enhanced entity resolution with multi-modal matching and LLM disambiguation"""
    
    def __init__(self):
        self.cache = {}  # Simple in-memory cache
        self.batch_size = 100
        self.domain_weights = {
            "Person": {"fuzzy": 0.4, "embedding": 0.4, "semantic": 0.2},
            "Organization": {"fuzzy": 0.3, "embedding": 0.5, "semantic": 0.2},
            "Location": {"fuzzy": 0.5, "embedding": 0.3, "semantic": 0.2},
            "Concept": {"fuzzy": 0.2, "embedding": 0.6, "semantic": 0.2},
            "default": {"fuzzy": 0.3, "embedding": 0.5, "semantic": 0.2}
        }
    
    async def resolve_entities_batch(
        self, 
        mentions: List[Dict[str, Any]], 
        doc_id: Optional[str] = None,
        domain: Optional[str] = None
    ) -> List[ResolutionResult]:
        """
        Resolve a batch of entity mentions with enhanced matching
        """
        start_time = time.time()
        results = []
        
        # Preprocess mentions
        processed_mentions = await self._preprocess_mentions(mentions)
        
        # Get embeddings for all mentions
        embeddings = await self._get_embeddings_batch([m["normalized_text"] for m in processed_mentions])
        
        # Process in batches for efficiency
        for i in range(0, len(processed_mentions), self.batch_size):
            batch = processed_mentions[i:i + self.batch_size]
            batch_embeddings = embeddings[i:i + self.batch_size]
            
            batch_results = await self._resolve_batch(batch, batch_embeddings, doc_id, domain)
            results.extend(batch_results)
        
        # Post-process for consistency
        results = await self._ensure_consistency(results)
        
        processing_time = time.time() - start_time
        logger.info(f"Resolved {len(mentions)} entities in {processing_time:.2f}s")
        
        return results
    
    async def _preprocess_mentions(self, mentions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Preprocess entity mentions for better matching"""
        processed = []
        
        for mention in mentions:
            text = mention.get("text", "")
            entity_type = mention.get("type", "Entity")
            
            # Advanced normalization
            normalized = self._advanced_normalize(text)
            
            # Extract features
            features = {
                "original_text": text,
                "normalized_text": normalized,
                "entity_type": entity_type,
                "length": len(text),
                "word_count": len(text.split()),
                "has_numbers": any(c.isdigit() for c in text),
                "has_special_chars": any(not c.isalnum() and not c.isspace() for c in text),
                "is_acronym": text.isupper() and len(text) <= 5,
                "confidence": mention.get("confidence", 1.0)
            }
            
            processed.append(features)
        
        return processed
    
    def _advanced_normalize(self, text: str) -> str:
        """Advanced text normalization for entity matching"""
        if not text:
            return ""
        
        # Basic cleaning
        text = text.strip()
        text = " ".join(text.split())
        
        # Handle common variations
        text = text.replace("&", "and")
        text = text.replace("'", "'")
        text = text.replace(""", '"')
        text = text.replace(""", '"')
        
        # Remove common prefixes/suffixes
        prefixes_to_remove = ["Mr.", "Ms.", "Dr.", "Prof.", "The "]
        for prefix in prefixes_to_remove:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        return text
    
    async def _get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for a batch of texts"""
        try:
            embeddings = EMBED_MODEL.encode(texts, convert_to_tensor=False)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Failed to get embeddings: {str(e)}")
            return [[0.0] * EMBED_DIM for _ in texts]
    
    async def _resolve_batch(
        self, 
        mentions: List[Dict[str, Any]], 
        embeddings: List[List[float]], 
        doc_id: Optional[str],
        domain: Optional[str]
    ) -> List[ResolutionResult]:
        """Resolve a batch of entity mentions"""
        results = []
        
        for mention, embedding in zip(mentions, embeddings):
            try:
                result = await self._resolve_single_entity(mention, embedding, doc_id, domain)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to resolve entity {mention['original_text']}: {str(e)}")
                # Create fallback result
                fallback_result = ResolutionResult(
                    canonical_entity=EntityCandidate(
                        entity_id=str(uuid4()),
                        name=mention["normalized_text"],
                        entity_type=mention["entity_type"],
                        aliases=[mention["original_text"]],
                        embedding=embedding,
                        confidence=0.3,
                        source="new",
                        metadata={"error": str(e)}
                    ),
                    resolution_method="error_fallback",
                    confidence=0.3,
                    reasoning=f"Resolution failed: {str(e)}",
                    merged_entities=[],
                    processing_time=0.0
                )
                results.append(fallback_result)
        
        return results
    
    async def _resolve_single_entity(
        self, 
        mention: Dict[str, Any], 
        embedding: List[float], 
        doc_id: Optional[str],
        domain: Optional[str]
    ) -> ResolutionResult:
        """Resolve a single entity mention"""
        start_time = time.time()
        
        # Step 1: Find candidate entities
        candidates = await self._find_candidates(mention, embedding)
        
        # Step 2: Score candidates using multi-modal approach
        scored_candidates = await self._score_candidates(mention, embedding, candidates, domain)
        
        # Step 3: Select best candidate or create new entity
        if scored_candidates and scored_candidates[0]["confidence"] >= CONFIDENCE_THRESHOLD:
            # Use best candidate
            best_candidate = scored_candidates[0]
            result = await self._merge_with_existing(mention, embedding, best_candidate, doc_id)
        else:
            # Use LLM for disambiguation or create new entity
            result = await self._llm_disambiguation_or_new(mention, embedding, scored_candidates, doc_id)
        
        result.processing_time = time.time() - start_time
        return result
    
    async def _find_candidates(self, mention: Dict[str, Any], embedding: List[float]) -> List[Dict[str, Any]]:
        """Find candidate entities using multiple methods"""
        candidates = []
        
        # Method 1: Exact match
        exact_candidates = await self._find_exact_matches(mention["normalized_text"])
        candidates.extend(exact_candidates)
        
        # Method 2: Fuzzy match
        fuzzy_candidates = await self._find_fuzzy_matches(mention["normalized_text"])
        candidates.extend(fuzzy_candidates)
        
        # Method 3: Embedding similarity
        embedding_candidates = await self._find_embedding_matches(embedding)
        candidates.extend(embedding_candidates)
        
        # Remove duplicates and sort by relevance
        unique_candidates = self._deduplicate_candidates(candidates)
        return unique_candidates[:NEAREST_K]
    
    async def _find_exact_matches(self, text: str) -> List[Dict[str, Any]]:
        """Find exact matches in the database"""
        try:
            with neo4j_driver.session() as session:
                result = session.run(
                    "MATCH (e:Entity) WHERE e.normalized_name = $text RETURN e",
                    text=text.lower()
                )
                matches = []
                for record in result:
                    entity = record["e"]
                    matches.append({
                        "entity_id": entity.get("entity_id"),
                        "name": entity.get("name"),
                        "entity_type": entity.get("type", "Entity"),
                        "aliases": entity.get("aliases", []),
                        "match_type": "exact",
                        "score": 1.0
                    })
                return matches
        except Exception as e:
            logger.error(f"Failed to find exact matches: {str(e)}")
            return []
    
    async def _find_fuzzy_matches(self, text: str) -> List[Dict[str, Any]]:
        """Find fuzzy matches in the database"""
        try:
            with neo4j_driver.session() as session:
                result = session.run(
                    "MATCH (e:Entity) RETURN e LIMIT 1000"  # Limit for performance
                )
                matches = []
                for record in result:
                    entity = record["e"]
                    entity_name = entity.get("name", "")
                    fuzzy_score = fuzz.token_sort_ratio(text.lower(), entity_name.lower())
                    
                    if fuzzy_score >= FUZZY_THRESHOLD:
                        matches.append({
                            "entity_id": entity.get("entity_id"),
                            "name": entity_name,
                            "entity_type": entity.get("type", "Entity"),
                            "aliases": entity.get("aliases", []),
                            "match_type": "fuzzy",
                            "score": fuzzy_score / 100.0
                        })
                
                # Sort by score and return top matches
                matches.sort(key=lambda x: x["score"], reverse=True)
                return matches[:5]
        except Exception as e:
            logger.error(f"Failed to find fuzzy matches: {str(e)}")
            return []
    
    async def _find_embedding_matches(self, embedding: List[float]) -> List[Dict[str, Any]]:
        """Find embedding similarity matches"""
        try:
            results = qdrant_client.search(
                collection_name=ENTITY_COLLECTION,
                query_vector=embedding,
                limit=NEAREST_K
            )
            
            matches = []
            for hit in results:
                payload = hit.payload or {}
                matches.append({
                    "entity_id": hit.id,
                    "name": payload.get("name", ""),
                    "entity_type": payload.get("type", "Entity"),
                    "aliases": payload.get("aliases", []),
                    "match_type": "embedding",
                    "score": 1.0 - hit.score,  # Convert distance to similarity
                    "embedding": hit.vector
                })
            return matches
        except Exception as e:
            logger.error(f"Failed to find embedding matches: {str(e)}")
            return []
    
    def _deduplicate_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate candidates and merge scores"""
        seen = {}
        for candidate in candidates:
            entity_id = candidate["entity_id"]
            if entity_id in seen:
                # Merge scores
                seen[entity_id]["score"] = max(seen[entity_id]["score"], candidate["score"])
                seen[entity_id]["match_types"] = seen[entity_id].get("match_types", [seen[entity_id]["match_type"]])
                seen[entity_id]["match_types"].append(candidate["match_type"])
            else:
                candidate["match_types"] = [candidate["match_type"]]
                seen[entity_id] = candidate
        
        return list(seen.values())
    
    async def _score_candidates(
        self, 
        mention: Dict[str, Any], 
        embedding: List[float], 
        candidates: List[Dict[str, Any]],
        domain: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Score candidates using multi-modal approach"""
        entity_type = mention["entity_type"]
        weights = self.domain_weights.get(entity_type, self.domain_weights["default"])
        
        scored_candidates = []
        for candidate in candidates:
            # Calculate different similarity scores
            fuzzy_score = self._calculate_fuzzy_score(mention["normalized_text"], candidate["name"])
            embedding_score = self._calculate_embedding_score(embedding, candidate.get("embedding"))
            semantic_score = self._calculate_semantic_score(mention, candidate)
            
            # Weighted combination
            final_score = (
                weights["fuzzy"] * fuzzy_score +
                weights["embedding"] * embedding_score +
                weights["semantic"] * semantic_score
            )
            
            # Type compatibility bonus
            if mention["entity_type"] == candidate["entity_type"]:
                final_score *= 1.1
            
            candidate["final_score"] = final_score
            candidate["fuzzy_score"] = fuzzy_score
            candidate["embedding_score"] = embedding_score
            candidate["semantic_score"] = semantic_score
            candidate["confidence"] = min(final_score, 1.0)
            
            scored_candidates.append(candidate)
        
        # Sort by final score
        scored_candidates.sort(key=lambda x: x["final_score"], reverse=True)
        return scored_candidates
    
    def _calculate_fuzzy_score(self, text1: str, text2: str) -> float:
        """Calculate fuzzy matching score"""
        return fuzz.token_sort_ratio(text1.lower(), text2.lower()) / 100.0
    
    def _calculate_embedding_score(self, emb1: List[float], emb2: Optional[List[float]]) -> float:
        """Calculate embedding similarity score"""
        if not emb2:
            return 0.0
        try:
            similarity = cosine_similarity([emb1], [emb2])[0][0]
            return float(similarity)
        except Exception:
            return 0.0
    
    def _calculate_semantic_score(self, mention: Dict[str, Any], candidate: Dict[str, Any]) -> float:
        """Calculate semantic similarity score"""
        # This could be enhanced with more sophisticated semantic analysis
        # For now, use a simple heuristic based on entity type and context
        type_match = 1.0 if mention["entity_type"] == candidate["entity_type"] else 0.5
        length_similarity = 1.0 - abs(len(mention["normalized_text"]) - len(candidate["name"])) / max(len(mention["normalized_text"]), len(candidate["name"]))
        return (type_match + length_similarity) / 2.0
    
    async def _merge_with_existing(
        self, 
        mention: Dict[str, Any], 
        embedding: List[float], 
        candidate: Dict[str, Any],
        doc_id: Optional[str]
    ) -> ResolutionResult:
        """Merge mention with existing entity"""
        entity_id = candidate["entity_id"]
        
        # Update aliases
        aliases = candidate.get("aliases", [])
        if mention["original_text"] not in aliases:
            aliases.append(mention["original_text"])
        
        # Update in Neo4j
        await self._update_entity_aliases(entity_id, aliases)
        
        # Update in Qdrant
        await self._update_entity_embedding(entity_id, embedding, {"aliases": aliases})
        
        canonical_entity = EntityCandidate(
            entity_id=entity_id,
            name=candidate["name"],
            entity_type=candidate["entity_type"],
            aliases=aliases,
            embedding=embedding,
            confidence=candidate["confidence"],
            source="existing",
            metadata={"merged_from": mention["original_text"]}
        )
        
        return ResolutionResult(
            canonical_entity=canonical_entity,
            resolution_method="automatic_merge",
            confidence=candidate["confidence"],
            reasoning=f"Merged with existing entity based on {candidate['match_types']}",
            merged_entities=[mention["original_text"]],
            processing_time=0.0
        )
    
    async def _llm_disambiguation_or_new(
        self, 
        mention: Dict[str, Any], 
        embedding: List[float], 
        candidates: List[Dict[str, Any]],
        doc_id: Optional[str]
    ) -> ResolutionResult:
        """Use LLM for disambiguation or create new entity"""
        if not candidates:
            # No candidates, create new entity
            return await self._create_new_entity(mention, embedding, doc_id)
        
        # Use LLM for disambiguation
        disambiguation_result = await self._llm_disambiguation(mention, candidates)
        
        if disambiguation_result["action"] == "merge":
            # Merge with selected candidate
            selected_candidate = disambiguation_result["selected_candidate"]
            return await self._merge_with_existing(mention, embedding, selected_candidate, doc_id)
        else:
            # Create new entity
            return await self._create_new_entity(mention, embedding, doc_id)
    
    async def _llm_disambiguation(self, mention: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Use LLM to disambiguate between candidates"""
        try:
            prompt = f"""
            You are an expert entity disambiguation system. Given a mention and candidate entities, decide whether to merge or create a new entity.
            
            Mention: "{mention['original_text']}" (Type: {mention['entity_type']})
            
            Candidates:
            """
            
            for i, candidate in enumerate(candidates[:5]):
                prompt += f"{i+1}. {candidate['name']} (Type: {candidate['entity_type']}, Score: {candidate['final_score']:.3f})\n"
            
            prompt += """
            
            Return JSON with:
            {
              "action": "merge|create_new",
              "selected_candidate_index": 0,
              "reasoning": "Explanation of decision",
              "confidence": 0.8
            }
            """
            
            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=500
                )
                response = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=500
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available")
            
            # Parse response
            try:
                result = loads_llm(response)
                if result["action"] == "merge":
                    selected_index = result.get("selected_candidate_index", 0)
                    result["selected_candidate"] = candidates[selected_index]
                return result
            except Exception as e:
                logger.error(f"Failed to parse LLM disambiguation result: {str(e)}")
                return {"action": "create_new", "reasoning": "LLM parsing failed", "confidence": 0.3}
                
        except Exception as e:
            logger.error(f"LLM disambiguation failed: {str(e)}")
            return {"action": "create_new", "reasoning": f"LLM disambiguation failed: {str(e)}", "confidence": 0.3}
    
    async def _create_new_entity(
        self, 
        mention: Dict[str, Any], 
        embedding: List[float], 
        doc_id: Optional[str]
    ) -> ResolutionResult:
        """Create a new canonical entity"""
        entity_id = str(uuid4())
        canonical_name = mention["normalized_text"]
        
        # Create in Neo4j
        await self._create_entity_in_neo4j(entity_id, canonical_name, mention, [mention["original_text"]])
        
        # Create in Qdrant
        await self._create_entity_in_qdrant(entity_id, canonical_name, embedding, mention, doc_id)
        
        canonical_entity = EntityCandidate(
            entity_id=entity_id,
            name=canonical_name,
            entity_type=mention["entity_type"],
            aliases=[mention["original_text"]],
            embedding=embedding,
            confidence=0.9,
            source="new",
            metadata={"created_from_doc": doc_id}
        )
        
        return ResolutionResult(
            canonical_entity=canonical_entity,
            resolution_method="new_entity",
            confidence=0.9,
            reasoning="Created new entity - no suitable matches found",
            merged_entities=[],
            processing_time=0.0
        )
    
    async def _update_entity_aliases(self, entity_id: str, aliases: List[str]):
        """Update entity aliases in Neo4j"""
        try:
            with neo4j_driver.session() as session:
                session.run(
                    """
                    MATCH (e:Entity {entity_id: $entity_id})
                    SET e.aliases = $aliases, e.updated_at = datetime()
                    """,
                    entity_id=entity_id,
                    aliases=aliases
                )
        except Exception as e:
            logger.error(f"Failed to update entity aliases: {str(e)}")
    
    async def _update_entity_embedding(self, entity_id: str, embedding: List[float], metadata: Dict[str, Any]):
        """Update entity embedding in Qdrant"""
        try:
            qdrant_client.update(
                collection_name=ENTITY_COLLECTION,
                point_id=entity_id,
                vector=embedding,
                payload=metadata
            )
        except Exception as e:
            logger.error(f"Failed to update entity embedding: {str(e)}")
    
    async def _create_entity_in_neo4j(self, entity_id: str, name: str, mention: Dict[str, Any], aliases: List[str]):
        """Create entity in Neo4j"""
        try:
            with neo4j_driver.session() as session:
                session.run(
                    """
                    CREATE (e:Entity {
                        entity_id: $entity_id,
                        name: $name,
                        type: $type,
                        aliases: $aliases,
                        created_at: datetime(),
                        updated_at: datetime()
                    })
                    """,
                    entity_id=entity_id,
                    name=name,
                    type=mention["entity_type"],
                    aliases=aliases
                )
        except Exception as e:
            logger.error(f"Failed to create entity in Neo4j: {str(e)}")
    
    async def _create_entity_in_qdrant(self, entity_id: str, name: str, embedding: List[float], mention: Dict[str, Any], doc_id: Optional[str]):
        """Create entity in Qdrant"""
        try:
            point = q_models.PointStruct(
                id=entity_id,
                vector=embedding,
                payload={
                    "name": name,
                    "type": mention["entity_type"],
                    "aliases": [mention["original_text"]],
                    "created_from_doc": doc_id,
                    "created_at": time.time()
                }
            )
            qdrant_client.upsert(collection_name=ENTITY_COLLECTION, points=[point])
        except Exception as e:
            logger.error(f"Failed to create entity in Qdrant: {str(e)}")
    
    async def _ensure_consistency(self, results: List[ResolutionResult]) -> List[ResolutionResult]:
        """Ensure consistency across resolution results"""
        # This could include cross-validation, conflict resolution, etc.
        # For now, return results as-is
        return results

# Global instance
enhanced_resolver = EnhancedEntityResolver()


# ---------------------------
# Legacy compatibility functions
# ---------------------------
def normalize_text(s: str) -> str:
    """Legacy normalization function for backward compatibility"""
    if not s:
        return ""
    s = s.strip()
    s = " ".join(s.split())
    return s

def cosine_distance(a, b):
    """Legacy cosine distance function"""
    if a is None or b is None:
        return 1.0
    try:
        sim = cosine_similarity([a], [b])[0][0]
        return 1.0 - float(sim)
    except Exception:
        return 1.0

def get_embedding(text: str):
    """Legacy embedding function"""
    text = normalize_text(text)
    return EMBED_MODEL.encode(text).tolist()

def query_qdrant_for_entities(vec: List[float], limit: int = NEAREST_K):
    """Legacy Qdrant query function"""
    try:
        res = qdrant_client.search(
            collection_name=ENTITY_COLLECTION,
            query_vector=vec,
            limit=limit
        )
        return res
    except Exception as e:
        logger.warning("Qdrant query failed: %s", e)
        return []

def fuzzy_score(a: str, b: str) -> float:
    """Legacy fuzzy scoring function"""
    if not a or not b:
        return 0.0
    return fuzz.token_sort_ratio(a, b)

def choose_canonical_label(candidates: List[Dict], mention: str) -> str:
    """Legacy canonical label selection"""
    prompt = (
        "You are an expert entity canonicalizer. Given a mention and a list of candidate canonical labels (with short reasons), "
        "select the best canonical label or return the mention itself if none match.\n\n"
        f"Mention: \"{mention}\"\n\nCandidates:\n"
    )
    for i, c in enumerate(candidates):
        prompt += f"{i+1}. Label: \"{c['label']}\". Aliases: {c.get('aliases', [])}. Note: {c.get('reason','')}\n"

    prompt += "\nReturn ONLY the chosen label as a single-line JSON string, no other text."

    try:
        if groq_client:
            resp = groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                temperature=0.0,
            )
            chosen = resp.choices[0].message.content.strip().strip('"').strip()
            return chosen
        else:
            raise Exception("No LLM client available")
    except Exception as e:
        logger.warning("LLM canonicalization failed: %s", e)
        best = candidates[0]['label'] if candidates else mention
        return best

def upsert_entity_to_qdrant(entity_id: str, name: str, embedding: List[float], meta: Dict):
    """Legacy Qdrant upsert function"""
    try:
        point = q_models.PointStruct(id=entity_id, vector=embedding, payload=meta)
        qdrant_client.upsert(collection_name=ENTITY_COLLECTION, points=[point])
    except Exception as e:
        logger.error("Failed to upsert entity to Qdrant: %s", e)

def upsert_entity_to_neo4j(entity_id: str, name: str, properties: Dict):
    """Legacy Neo4j upsert function"""
    try:
        with neo4j_driver.session() as session:
            session.run(
                """
                MERGE (e:Entity {entity_id: $entity_id})
                SET e.name = $name, e.normalized_name = $normalized, e.updated_at = datetime()
                WITH e
                UNWIND $aliases AS alias
                MERGE (a:Alias {name:alias})
                MERGE (e)-[:HAS_ALIAS]->(a)
                """,
                entity_id=entity_id,
                name=name,
                normalized=normalize_text(name).lower(),
                aliases=properties.get("aliases", []),
            )
    except Exception as e:
        logger.error("Failed to upsert entity to Neo4j: %s", e)

# ---------------------------
# Enhanced API with backward compatibility
# ---------------------------
async def resolve_and_merge_entities_enhanced(
    mentions: List[Dict[str, Any]], 
    doc_id: Optional[str] = None,
    domain: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Enhanced entity resolution with multi-modal matching and LLM disambiguation.
    
    Args:
        mentions: List of entity mentions with structure {"text": str, "type": str, "confidence": float}
        doc_id: Document ID for tracking
        domain: Domain context for better matching
    
    Returns:
        List of resolved entities with enhanced metadata
    """
    try:
        results = await enhanced_resolver.resolve_entities_batch(mentions, doc_id, domain)
        
        # Convert to legacy format for backward compatibility
        resolved = []
        for result in results:
            entity = result.canonical_entity
            resolved.append({
                "entity_id": entity.entity_id,
                "canonical_name": entity.name,
                "aliases": entity.aliases,
                "entity_type": entity.entity_type,
                "confidence": entity.confidence,
                "resolution_method": result.resolution_method,
                "reasoning": result.reasoning,
                "merged": result.resolution_method != "new_entity",
                "processing_time": result.processing_time,
                "metadata": entity.metadata
            })
        
        return resolved
        
    except Exception as e:
        logger.error(f"Enhanced entity resolution failed: {str(e)}")
        # Fallback to legacy method
        return resolve_and_merge_entities([m.get("text", str(m)) for m in mentions], doc_id)

def resolve_and_merge_entities(mentions: List[str], doc_id: Optional[str] = None) -> List[Dict]:
    """
    Legacy entity resolution function for backward compatibility.
    
    Args:
        mentions: List of mention strings
        doc_id: Document ID for tracking
    
    Returns:
        List of canonical entities in legacy format
    """
    resolved = []
    for mention in mentions:
        mention_norm = normalize_text(mention)
        emb = get_embedding(mention_norm)
        qres = query_qdrant_for_entities(emb, limit=NEAREST_K)

        # Build candidate list with combined signals
        candidates = []
        for hit in qres:
            payload = getattr(hit, "payload", {}) or {}
            label = payload.get("name") or payload.get("label") or payload.get("canonical_name")
            if label is None:
                continue
            existing_vec = payload.get("vector")
            try:
                hit_vec = hit.vector if hasattr(hit, "vector") else None
            except Exception:
                hit_vec = None
            embed_dist = cosine_distance(emb, hit_vec) if hit_vec is not None else 1.0
            fuzz_score = fuzzy_score(mention_norm.lower(), label.lower())
            candidates.append({
                "id": hit.id,
                "label": label,
                "payload": payload,
                "embed_dist": embed_dist,
                "fuzz": fuzz_score
            })

        # Sort candidates by combined heuristic
        candidates = sorted(candidates, key=lambda c: (c["embed_dist"], -c["fuzz"]))

        # Decide merge if matches thresholds
        if candidates:
            top = candidates[0]
            if top["fuzz"] >= FUZZY_THRESHOLD or top["embed_dist"] <= EMBED_DIST_THRESHOLD:
                canonical_id = top["id"]
                canonical_name = top["label"]
                upsert_entity_to_neo4j(canonical_id, canonical_name, {"aliases": [mention_norm]})
                
                # Update qdrant payload
                try:
                    payload = top.get("payload", {})
                    aliases = payload.get("aliases", [])
                    if mention_norm not in aliases:
                        aliases.append(mention_norm)
                        qdrant_client.update(
                            collection_name=ENTITY_COLLECTION,
                            point_id=canonical_id,
                            payload={"aliases": aliases}
                        )
                except Exception:
                    pass
                
                resolved.append({
                    "entity_id": canonical_id,
                    "canonical_name": canonical_name,
                    "aliases": [mention_norm],
                    "merged": True
                })
                continue

        # Use LLM for disambiguation
        llm_candidates = [
            {
                "label": c["label"], 
                "aliases": c["payload"].get("aliases", []), 
                "reason": f"embed_dist={c['embed_dist']:.3f}, fuzz={c['fuzz']}"
            } 
            for c in candidates[:5]
        ]
        chosen_label = choose_canonical_label(llm_candidates, mention_norm) if llm_candidates else mention_norm

        # Check if chosen label matches existing candidate
        matched_id = None
        for c in candidates:
            if c["label"].lower() == chosen_label.lower():
                matched_id = c["id"]
                canonical_name = c["label"]
                break

        if matched_id:
            upsert_entity_to_neo4j(matched_id, canonical_name, {"aliases": [mention_norm]})
            resolved.append({
                "entity_id": matched_id,
                "canonical_name": canonical_name,
                "aliases": [mention_norm],
                "merged": True
            })
            continue

        # Create new entity
        new_id = str(uuid4())
        new_name = chosen_label
        upsert_entity_to_neo4j(new_id, new_name, {"aliases": [mention_norm]})
        upsert_entity_to_qdrant(new_id, new_name, emb, {"name": new_name, "aliases": [mention_norm], "created_from_doc": doc_id})
        resolved.append({
            "entity_id": new_id,
            "canonical_name": new_name,
            "aliases": [mention_norm],
            "merged": False
        })

    return resolved
