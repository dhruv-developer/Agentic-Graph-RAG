from app.utils.llm_json import loads_llm
"""
Enhanced Agentic Router: Advanced ParserAgent, PlannerAgent, Router with dynamic tool selection and multi-step reasoning.

- ParserAgent: Advanced query analysis with intent classification, entity extraction, and complexity assessment
- PlannerAgent: Intelligent planning with multi-step reasoning and dynamic tool selection
- Router: Executes complex plans with iterative refinement and streaming responses
- ReasoningEngine: Multi-step reasoning with chain-of-thought and self-correction

This system supports:
- Dynamic tool selection based on query complexity
- Multi-step reasoning with iterative refinement
- Streaming responses with reasoning chains
- Hybrid retrieval strategies
- Performance optimization
"""

import os
import logging
import asyncio
import json
from typing import Dict, Any, List, Optional, AsyncGenerator, Tuple
from groq import Groq
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from app.config import qdrant_client, neo4j_driver, mongo_db, settings
from app.services.entity_resolution import resolve_and_merge_entities, get_embedding
from app.services.query_generation_service import QueryGenerationService
from app.services.graph_database_interface import graph_db

logger = logging.getLogger("agent_router")
logger.setLevel(logging.INFO)

# Groq client
GROQ_CLIENT = Groq(api_key=os.getenv("GROQ_API_KEY", os.getenv("GROQ_API_KEY", "")))
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Reuse embedding model
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2", device=__import__('os').getenv('EMBED_DEVICE') or None)

# --- Enhanced ParserAgent ---
class ParserAgent:
    @staticmethod
    async def analyze_query(query: str) -> Dict[str, Any]:
        """
        Advanced query analysis with intent classification, entity extraction, and complexity assessment.
        Returns comprehensive analysis including reasoning steps and tool recommendations.
        """
        try:
            # Enhanced LLM prompt for comprehensive analysis
            prompt = f"""
            You are an expert query analyzer for a knowledge graph system.
            
            Analyze the following query comprehensively:
            
            Query: "{query}"
            
            Provide detailed analysis in JSON format:
            {{
              "intent": "semantic|graph|filter|hybrid|complex",
              "complexity": "simple|medium|complex|multi_step",
              "entities": [
                {{"name": "entity_name", "type": "Person|Organization|Concept|etc", "confidence": 0.9}}
              ],
              "relationships": [
                {{"source": "entity1", "target": "entity2", "relation": "relationship_type"}}
              ],
              "filters": {{
                "temporal": {{"start_date": null, "end_date": null}},
                "categorical": {{"category": "value"}},
                "numerical": {{"min": null, "max": null}}
              }},
              "reasoning_steps": [
                "Step 1: Identify main entities and concepts",
                "Step 2: Determine relationship patterns",
                "Step 3: Assess query complexity"
              ],
              "recommended_tools": ["vector_search", "graph_traversal", "cypher_generation"],
              "estimated_processing_time": "fast|medium|slow",
              "confidence_score": 0.85
            }}
            """
            
            # Use the best available LLM
            if settings.GROQ_API_KEY:
                client = Groq(api_key=settings.GROQ_API_KEY)
                completion = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            elif settings.OPENAI_API_KEY:
                client = OpenAI(api_key=settings.OPENAI_API_KEY)
                completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available")
            
            # Parse response
            try:
                analysis = loads_llm(response)
            except Exception as e:
                # Fallback analysis
                analysis = {
                    "intent": "semantic",
                    "complexity": "simple",
                    "entities": [],
                    "relationships": [],
                    "filters": {},
                    "reasoning_steps": ["Fallback analysis used"],
                    "recommended_tools": ["vector_search"],
                    "estimated_processing_time": "fast",
                    "confidence_score": 0.5
                }
            
            # Add query metadata
            analysis["query_length"] = len(query)
            analysis["word_count"] = len(query.split())
            analysis["has_question_words"] = any(word in query.lower() for word in ["what", "how", "why", "when", "where", "who"])
            
            return analysis
            
        except Exception as e:
            logger.error(f"Query analysis failed: {str(e)}")
            # Return minimal fallback
            return {
                "intent": "semantic",
                "complexity": "simple",
                "entities": [],
                "relationships": [],
                "filters": {},
                "reasoning_steps": [f"Analysis failed: {str(e)}"],
                "recommended_tools": ["vector_search"],
                "estimated_processing_time": "fast",
                "confidence_score": 0.3,
                "error": str(e)
            }


# --- VectorAgent ---
class VectorAgent:
    @staticmethod
    def search(query: str, top_k: int = 5) -> List[Dict]:
        vec = EMBED_MODEL.encode(query).tolist()
        try:
            results = qdrant_client.search(collection_name=os.getenv("RAG_COLLECTION", "entities"), query_vector=vec, limit=top_k)
            # map to simple dicts
            out = []
            for r in results:
                out.append({
                    "id": r.id,
                    "score": getattr(r, "score", None),
                    "payload": getattr(r, "payload", {})
                })
            return out
        except Exception as e:
            logger.warning("Vector search failed: %s", e)
            return []


# --- GraphAgent ---
class GraphAgent:
    @staticmethod
    def search_entities(keyword: str, top_k: int = 5) -> List[Dict]:
        try:
            with neo4j_driver.session() as session:
                q = """
                MATCH (e:Entity)-[r]->(o)
                WHERE toLower(e.name) CONTAINS toLower($kw) OR toLower(o.name) CONTAINS toLower($kw)
                RETURN e.entity_id AS id, e.name AS name, type(r) AS rel, o.entity_id AS oid, o.name AS oname
                LIMIT $top_k
                """
                res = session.run(q, kw=keyword, top_k=top_k)
                out = []
                for r in res:
                    out.append({
                        "id": r["id"],
                        "name": r["name"],
                        "relation": r["rel"],
                        "related_id": r["oid"],
                        "related_name": r["oname"]
                    })
                return out
        except Exception as e:
            logger.warning("GraphAgent error: %s", e)
            return []


# --- FilterAgent (metadata filters via Mongo) ---
class FilterAgent:
    @staticmethod
    def apply_filters(filters: Dict[str, Any], top_k: int = 10):
        try:
            q = {}
            # naive implementation: convert simple eq filters to mongo query
            for k, v in (filters or {}).items():
                q[k] = v
            docs = list(mongo_db.documents.find(q).limit(top_k))
            return docs
        except Exception as e:
            logger.warning("FilterAgent error: %s", e)
            return []


# --- Enhanced PlannerAgent ---
class PlannerAgent:
    @staticmethod
    async def create_execution_plan(analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create intelligent execution plan based on query analysis.
        Supports multi-step reasoning and dynamic tool selection.
        """
        try:
            intent = analysis.get("intent", "semantic")
            complexity = analysis.get("complexity", "simple")
            entities = analysis.get("entities", [])
            relationships = analysis.get("relationships", [])
            recommended_tools = analysis.get("recommended_tools", [])
            
            # Create base plan
            plan = {
                "execution_mode": intent,
                "complexity": complexity,
                "steps": [],
                "reasoning_chain": [],
                "estimated_time": analysis.get("estimated_processing_time", "fast"),
                "confidence": analysis.get("confidence_score", 0.5),
                "tools_to_use": recommended_tools,
                "parallel_execution": False,
                "iterative_refinement": False
            }
            
            # Determine execution strategy based on complexity
            if complexity == "simple":
                plan["steps"] = await PlannerAgent._create_simple_plan(intent, entities, recommended_tools)
            elif complexity == "medium":
                plan["steps"] = await PlannerAgent._create_medium_plan(intent, entities, relationships, recommended_tools)
                plan["parallel_execution"] = True
            elif complexity in ["complex", "multi_step"]:
                plan["steps"] = await PlannerAgent._create_complex_plan(intent, entities, relationships, recommended_tools)
                plan["parallel_execution"] = True
                plan["iterative_refinement"] = True
            
            # Add reasoning chain
            plan["reasoning_chain"] = [
                f"Analyzed query intent: {intent}",
                f"Assessed complexity: {complexity}",
                f"Identified {len(entities)} entities and {len(relationships)} relationships",
                f"Selected {len(recommended_tools)} tools: {', '.join(recommended_tools)}",
                f"Created {len(plan['steps'])} execution steps"
            ]
            
            return plan
            
        except Exception as e:
            logger.error(f"Plan creation failed: {str(e)}")
            # Return fallback plan
            return {
                "execution_mode": "semantic",
                "complexity": "simple",
                "steps": [{"type": "vector_search", "parameters": {}, "reasoning": "Fallback plan"}],
                "reasoning_chain": [f"Plan creation failed: {str(e)}"],
                "estimated_time": "fast",
                "confidence": 0.3,
                "tools_to_use": ["vector_search"],
                "parallel_execution": False,
                "iterative_refinement": False
            }
    
    @staticmethod
    async def _create_simple_plan(intent: str, entities: List[Dict], tools: List[str]) -> List[Dict]:
        """Create simple execution plan"""
        steps = []
        
        if "vector_search" in tools:
            steps.append({
                "type": "vector_search",
                "parameters": {"top_k": 5},
                "reasoning": "Simple semantic search for relevant content"
            })
        
        if intent == "graph" and "graph_traversal" in tools:
            steps.append({
                "type": "graph_traversal",
                "parameters": {"entities": [e["name"] for e in entities[:3]]},
                "reasoning": "Direct graph traversal for relationship queries"
            })
        
        return steps
    
    @staticmethod
    async def _create_medium_plan(intent: str, entities: List[Dict], relationships: List[Dict], tools: List[str]) -> List[Dict]:
        """Create medium complexity execution plan"""
        steps = []
        
        # Start with vector search for context
        if "vector_search" in tools:
            steps.append({
                "type": "vector_search",
                "parameters": {"top_k": 10},
                "reasoning": "Initial semantic search for context"
            })
        
        # Add graph traversal for entities
        if entities and "graph_traversal" in tools:
            steps.append({
                "type": "graph_traversal",
                "parameters": {"entities": [e["name"] for e in entities[:5]]},
                "reasoning": "Graph traversal to find entity relationships"
            })
        
        # Add relationship analysis
        if relationships and "cypher_generation" in tools:
            steps.append({
                "type": "cypher_generation",
                "parameters": {"relationships": relationships},
                "reasoning": "Generate Cypher queries for specific relationships"
            })
        
        # Add result synthesis
        steps.append({
            "type": "result_synthesis",
            "parameters": {"strategy": "weighted_combination"},
            "reasoning": "Combine results from multiple sources"
        })
        
        return steps
    
    @staticmethod
    async def _create_complex_plan(intent: str, entities: List[Dict], relationships: List[Dict], tools: List[str]) -> List[Dict]:
        """Create complex multi-step execution plan"""
        steps = []
        
        # Phase 1: Initial exploration
        steps.append({
            "type": "vector_search",
            "parameters": {"top_k": 15},
            "reasoning": "Broad semantic search for initial context",
            "phase": "exploration"
        })
        
        # Phase 2: Entity-focused analysis
        if entities:
            steps.append({
                "type": "entity_analysis",
                "parameters": {"entities": entities},
                "reasoning": "Deep analysis of identified entities",
                "phase": "entity_focus"
            })
        
        # Phase 3: Relationship exploration
        if relationships:
            steps.append({
                "type": "relationship_exploration",
                "parameters": {"relationships": relationships},
                "reasoning": "Explore complex relationship patterns",
                "phase": "relationship_focus"
            })
        
        # Phase 4: Advanced graph queries
        if "cypher_generation" in tools:
            steps.append({
                "type": "advanced_graph_query",
                "parameters": {"complexity": "high"},
                "reasoning": "Execute complex graph queries",
                "phase": "advanced_analysis"
            })
        
        # Phase 5: Multi-step reasoning
        steps.append({
            "type": "multi_step_reasoning",
            "parameters": {"max_steps": 5},
            "reasoning": "Perform iterative reasoning and refinement",
            "phase": "reasoning"
        })
        
        # Phase 6: Final synthesis
        steps.append({
            "type": "comprehensive_synthesis",
            "parameters": {"include_reasoning": True},
            "reasoning": "Synthesize all findings with reasoning chain",
            "phase": "synthesis"
        })
        
        return steps


# --- ReasoningEngine ---
class ReasoningEngine:
    @staticmethod
    async def perform_multi_step_reasoning(
        query: str, 
        context: List[Dict[str, Any]], 
        max_steps: int = 5
    ) -> Dict[str, Any]:
        """Perform multi-step reasoning with chain-of-thought"""
        try:
            reasoning_steps = []
            current_context = context.copy()
            
            for step in range(max_steps):
                step_result = await ReasoningEngine._reasoning_step(
                    query, current_context, step + 1, reasoning_steps
                )
                
                reasoning_steps.append(step_result)
                current_context = step_result.get("updated_context", current_context)
                
                # Check if we have sufficient information
                if step_result.get("confidence", 0) > 0.8:
                    break
            
            return {
                "reasoning_steps": reasoning_steps,
                "final_context": current_context,
                "total_steps": len(reasoning_steps),
                "confidence": reasoning_steps[-1].get("confidence", 0) if reasoning_steps else 0
            }
            
        except Exception as e:
            logger.error(f"Multi-step reasoning failed: {str(e)}")
            return {
                "reasoning_steps": [{"step": 1, "reasoning": f"Reasoning failed: {str(e)}", "confidence": 0}],
                "final_context": context,
                "total_steps": 1,
                "confidence": 0
            }
    
    @staticmethod
    async def _reasoning_step(
        query: str, 
        context: List[Dict[str, Any]], 
        step_number: int,
        previous_steps: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Perform a single reasoning step"""
        try:
            # Build context for reasoning
            context_summary = "\n".join([f"- {c.get('type', 'unknown')}: {c.get('content', '')[:200]}" for c in context[:5]])
            previous_reasoning = "\n".join([f"Step {s.get('step', '?')}: {s.get('reasoning', '')}" for s in previous_steps])
            
            prompt = f"""
            You are performing step {step_number} of multi-step reasoning for this query: "{query}"
            
            Current context:
            {context_summary}
            
            Previous reasoning:
            {previous_reasoning}
            
            Analyze the current information and provide:
            1. What new insights can be derived?
            2. What additional information might be needed?
            3. How confident are you in the current understanding?
            
            Return JSON:
            {{
              "step": {step_number},
              "reasoning": "Your reasoning for this step",
              "insights": ["insight1", "insight2"],
              "confidence": 0.75,
              "needs_more_info": false,
              "updated_context": []
            }}
            """
            
            # Use LLM for reasoning
            if settings.GROQ_API_KEY:
                client = Groq(api_key=settings.GROQ_API_KEY)
                completion = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=1000
                )
                response = completion.choices[0].message.content.strip()
            elif settings.OPENAI_API_KEY:
                client = OpenAI(api_key=settings.OPENAI_API_KEY)
                completion = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=1000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available")
            
            # Parse response
            try:
                result = loads_llm(response)
            except Exception:
                result = {
                    "step": step_number,
                    "reasoning": f"Step {step_number}: Basic reasoning step",
                    "insights": [],
                    "confidence": 0.5,
                    "needs_more_info": False,
                    "updated_context": context
                }
            
            return result
            
        except Exception as e:
            logger.error(f"Reasoning step {step_number} failed: {str(e)}")
            return {
                "step": step_number,
                "reasoning": f"Step {step_number} failed: {str(e)}",
                "insights": [],
                "confidence": 0.3,
                "needs_more_info": True,
                "updated_context": context
            }

# --- Enhanced Router ---
class Router:
    @staticmethod
    async def route_query_async(query: str, top_k: int = 5, use_cache: bool = True) -> Dict[str, Any]:
        """
        Enhanced async query routing with multi-step reasoning and streaming support.
        """
        try:
            # Step 1: Analyze query
            analysis = await ParserAgent.analyze_query(query)
            
            # Step 2: Create execution plan
            plan = await PlannerAgent.create_execution_plan(analysis)
            
            # Step 3: Execute plan
            results = await Router._execute_plan(query, plan, top_k)
            
            # Step 4: Multi-step reasoning if needed
            if plan.get("iterative_refinement", False):
                reasoning_result = await ReasoningEngine.perform_multi_step_reasoning(
                    query, results.get("final_context", [])
                )
                results["reasoning"] = reasoning_result
            
            # Step 5: Final synthesis
            final_result = await Router._synthesize_results(query, results, analysis)
            
            return final_result
            
        except Exception as e:
            logger.error(f"Query routing failed: {str(e)}")
            return {
                "error": str(e),
                "query": query,
                "status": "failed"
            }
    
    @staticmethod
    async def _execute_plan(query: str, plan: Dict[str, Any], top_k: int) -> Dict[str, Any]:
        """Execute the planned steps"""
        results = {
            "vector": [],
            "graph": [],
            "filters": [],
            "cypher_results": [],
            "gremlin_results": [],
            "final_context": []
        }
        
        steps = plan.get("steps", [])
        parallel_execution = plan.get("parallel_execution", False)
        
        if parallel_execution:
            # Execute compatible steps in parallel
            await Router._execute_parallel_steps(query, steps, results, top_k)
        else:
            # Execute steps sequentially
            await Router._execute_sequential_steps(query, steps, results, top_k)
        
        return results
    
    @staticmethod
    async def _execute_sequential_steps(query: str, steps: List[Dict], results: Dict, top_k: int):
        """Execute steps sequentially"""
        for step in steps:
            step_type = step.get("type")
            parameters = step.get("parameters", {})
            
            if step_type == "vector_search":
                vector_results = VectorAgent.search(query, top_k=parameters.get("top_k", top_k))
                results["vector"].extend(vector_results)
            
            elif step_type == "graph_traversal":
                entities = parameters.get("entities", [])
                for entity in entities:
                    graph_results = GraphAgent.search_entities(entity, top_k=top_k)
                    results["graph"].extend(graph_results)
            
            elif step_type == "cypher_generation":
                relationships = parameters.get("relationships", [])
                for rel in relationships:
                    cypher_result = await QueryGenerationService.generate_cypher_from_natural_language(
                        f"Find {rel.get('source')} {rel.get('relation')} {rel.get('target')}"
                    )
                    results["cypher_results"].append(cypher_result)
            
            elif step_type == "filter":
                filters = parameters.get("filters", {})
                filter_results = FilterAgent.apply_filters(filters, top_k=top_k)
                results["filters"].extend(filter_results)
    
    @staticmethod
    async def _execute_parallel_steps(query: str, steps: List[Dict], results: Dict, top_k: int):
        """Execute compatible steps in parallel"""
        # Group steps by compatibility
        vector_steps = [s for s in steps if s.get("type") == "vector_search"]
        graph_steps = [s for s in steps if s.get("type") in ["graph_traversal", "cypher_generation"]]
        filter_steps = [s for s in steps if s.get("type") == "filter"]
        
        # Execute compatible groups in parallel
        tasks = []
        
        if vector_steps:
            tasks.append(Router._execute_vector_steps(query, vector_steps, results, top_k))
        
        if graph_steps:
            tasks.append(Router._execute_graph_steps(query, graph_steps, results, top_k))
        
        if filter_steps:
            tasks.append(Router._execute_filter_steps(query, filter_steps, results, top_k))
        
        if tasks:
            await asyncio.gather(*tasks)
    
    @staticmethod
    async def _execute_vector_steps(query: str, steps: List[Dict], results: Dict, top_k: int):
        """Execute vector search steps"""
        for step in steps:
            parameters = step.get("parameters", {})
            vector_results = VectorAgent.search(query, top_k=parameters.get("top_k", top_k))
            results["vector"].extend(vector_results)
    
    @staticmethod
    async def _execute_graph_steps(query: str, steps: List[Dict], results: Dict, top_k: int):
        """Execute graph-related steps"""
        for step in steps:
            step_type = step.get("type")
            parameters = step.get("parameters", {})
            
            if step_type == "graph_traversal":
                entities = parameters.get("entities", [])
                for entity in entities:
                    graph_results = GraphAgent.search_entities(entity, top_k=top_k)
                    results["graph"].extend(graph_results)
            
            elif step_type == "cypher_generation":
                relationships = parameters.get("relationships", [])
                for rel in relationships:
                    cypher_result = await QueryGenerationService.generate_cypher_from_natural_language(
                        f"Find {rel.get('source')} {rel.get('relation')} {rel.get('target')}"
                    )
                    results["cypher_results"].append(cypher_result)
    
    @staticmethod
    async def _execute_filter_steps(query: str, steps: List[Dict], results: Dict, top_k: int):
        """Execute filter steps"""
        for step in steps:
            parameters = step.get("parameters", {})
            filters = parameters.get("filters", {})
            filter_results = FilterAgent.apply_filters(filters, top_k=top_k)
            results["filters"].extend(filter_results)
    
    @staticmethod
    async def _synthesize_results(query: str, results: Dict[str, Any], analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Synthesize final results with reasoning"""
        # Build final context
        final_context = []
        
        # Add vector results
        for v in results.get("vector", []):
            payload = v.get("payload", {})
            text = payload.get("content") or payload.get("text") or payload.get("snippet") or ""
            if text:
                final_context.append({
                    "type": "vector",
                    "content": text,
                    "id": v.get("id"),
                    "score": v.get("score")
                })
        
        # Add graph results
        for g in results.get("graph", []):
            fact = f"{g.get('name')} -[{g.get('relation')}]-> {g.get('related_name')}"
            final_context.append({
                "type": "graph",
                "content": fact,
                "id": g.get("id")
            })
        
        # Add filter results
        for d in results.get("filters", []):
            snippet = (d.get("content") or str(d))[:1000]
            final_context.append({
                "type": "filter",
                "content": snippet,
                "id": d.get("_id")
            })
        
        return {
            "query": query,
            "analysis": analysis,
            "results": results,
            "final_context": final_context,
            "status": "success",
            "total_results": len(final_context)
        }
    
    @staticmethod
    async def stream_query_response(query: str, top_k: int = 5) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Stream query response with reasoning chains
        """
        try:
            # Yield initial analysis
            analysis = await ParserAgent.analyze_query(query)
            yield {
                "type": "analysis",
                "data": analysis,
                "step": "query_analysis"
            }
            
            # Yield execution plan
            plan = await PlannerAgent.create_execution_plan(analysis)
            yield {
                "type": "plan",
                "data": plan,
                "step": "execution_planning"
            }
            
            # Execute and stream results
            results = await Router._execute_plan(query, plan, top_k)
            
            # Stream individual result types
            if results.get("vector"):
                yield {
                    "type": "vector_results",
                    "data": results["vector"],
                    "step": "vector_search"
                }
            
            if results.get("graph"):
                yield {
                    "type": "graph_results",
                    "data": results["graph"],
                    "step": "graph_traversal"
                }
            
            if results.get("filters"):
                yield {
                    "type": "filter_results",
                    "data": results["filters"],
                    "step": "filter_application"
                }
            
            # Multi-step reasoning if needed
            if plan.get("iterative_refinement", False):
                reasoning_result = await ReasoningEngine.perform_multi_step_reasoning(
                    query, results.get("final_context", [])
                )
                yield {
                    "type": "reasoning",
                    "data": reasoning_result,
                    "step": "multi_step_reasoning"
                }
            
            # Final synthesis
            final_result = await Router._synthesize_results(query, results, analysis)
            yield {
                "type": "final_result",
                "data": final_result,
                "step": "synthesis"
            }
            
        except Exception as e:
            logger.error(f"Streaming query failed: {str(e)}")
            yield {
                "type": "error",
                "data": {"error": str(e)},
                "step": "error"
            }
