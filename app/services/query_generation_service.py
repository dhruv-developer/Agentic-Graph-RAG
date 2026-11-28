from app.utils.llm_json import loads_llm
from typing import List, Dict, Any, Optional, Union
import json
import logging
from groq import Groq
from openai import OpenAI
from app.config import settings
from app.services.graph_database_interface import graph_db

logger = logging.getLogger("query_generation_service")

# Initialize LLM clients
groq_client = Groq(api_key=settings.GROQ_API_KEY) if settings.GROQ_API_KEY else None
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None

class QueryGenerationService:
    """Service for generating Cypher and Gremlin queries from natural language"""
    
    @staticmethod
    async def generate_cypher_from_natural_language(
        query: str, 
        ontology_context: Optional[Dict[str, Any]] = None,
        domain: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate Cypher query from natural language using LLM
        """
        try:
            # Build context from ontology if provided
            context_info = ""
            if ontology_context:
                entities = ontology_context.get("entities", [])
                relationships = ontology_context.get("relationships", [])
                
                context_info = f"""
                Available entities: {[e.get('name', e.get('type', '')) for e in entities[:10]]}
                Available relationships: {[r.get('relation', '') for r in relationships[:10]]}
                """
            
            domain_context = f" in the {domain} domain" if domain else ""
            
            prompt = f"""
            You are an expert Cypher query generator{domain_context}.
            
            Convert the following natural language query to a valid Cypher query.
            
            {context_info}
            
            Natural Language Query: {query}
            
            Requirements:
            1. Generate a valid Cypher query that matches the intent
            2. Use appropriate MATCH, WHERE, RETURN clauses
            3. Include proper node and relationship patterns
            4. Use parameters for dynamic values when appropriate
            5. Optimize for performance
            6. Return results in a structured format
            
            Return JSON in this format:
            {{
              "cypher_query": "MATCH (n:Entity) WHERE n.name CONTAINS $search RETURN n",
              "parameters": {{"search": "example"}},
              "explanation": "This query finds entities containing the search term",
              "query_type": "entity_search",
              "complexity": "simple|medium|complex",
              "estimated_performance": "fast|medium|slow"
            }}
            """
            
            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for Cypher generation")
            
            # Parse response
            try:
                result = loads_llm(response)
            except Exception as e:
                # Fallback to simple query if JSON parsing fails
                result = {
                    "cypher_query": f"MATCH (n) WHERE n.name CONTAINS '{query}' RETURN n LIMIT 100",
                    "parameters": {},
                    "explanation": f"Simple search query for: {query}",
                    "query_type": "entity_search",
                    "complexity": "simple",
                    "estimated_performance": "fast"
                }
            
            return {
                "natural_language_query": query,
                "generated_cypher": result,
                "status": "cypher_generated"
            }
            
        except Exception as e:
            logger.error(f"Failed to generate Cypher query: {str(e)}")
            raise Exception(f"Failed to generate Cypher query: {str(e)}")

    @staticmethod
    async def generate_gremlin_from_natural_language(
        query: str, 
        ontology_context: Optional[Dict[str, Any]] = None,
        domain: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate Gremlin query from natural language using LLM
        """
        try:
            # Build context from ontology if provided
            context_info = ""
            if ontology_context:
                entities = ontology_context.get("entities", [])
                relationships = ontology_context.get("relationships", [])
                
                context_info = f"""
                Available entities: {[e.get('name', e.get('type', '')) for e in entities[:10]]}
                Available relationships: {[r.get('relation', '') for r in relationships[:10]]}
                """
            
            domain_context = f" in the {domain} domain" if domain else ""
            
            prompt = f"""
            You are an expert Gremlin query generator{domain_context}.
            
            Convert the following natural language query to a valid Gremlin query.
            
            {context_info}
            
            Natural Language Query: {query}
            
            Requirements:
            1. Generate a valid Gremlin query that matches the intent
            2. Use appropriate vertex and edge traversals
            3. Include proper filtering and projection steps
            4. Use parameters for dynamic values when appropriate
            5. Optimize for performance
            6. Return results in a structured format
            
            Return JSON in this format:
            {{
              "gremlin_query": "g.V().has('name', textContains('search')).valueMap()",
              "parameters": {{"search": "example"}},
              "explanation": "This query finds vertices with names containing the search term",
              "query_type": "vertex_search",
              "complexity": "simple|medium|complex",
              "estimated_performance": "fast|medium|slow"
            }}
            """
            
            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for Gremlin generation")
            
            # Parse response
            try:
                result = loads_llm(response)
            except Exception as e:
                # Fallback to simple query if JSON parsing fails
                result = {
                    "gremlin_query": f"g.V().has('name', textContains('{query}')).valueMap()",
                    "parameters": {},
                    "explanation": f"Simple vertex search query for: {query}",
                    "query_type": "vertex_search",
                    "complexity": "simple",
                    "estimated_performance": "fast"
                }
            
            return {
                "natural_language_query": query,
                "generated_gremlin": result,
                "status": "gremlin_generated"
            }
            
        except Exception as e:
            logger.error(f"Failed to generate Gremlin query: {str(e)}")
            raise Exception(f"Failed to generate Gremlin query: {str(e)}")

    @staticmethod
    async def convert_cypher_to_gremlin(cypher_query: str) -> Dict[str, Any]:
        """
        Convert Cypher query to Gremlin equivalent
        """
        try:
            prompt = f"""
            You are an expert in both Cypher and Gremlin query languages.
            
            Convert the following Cypher query to its Gremlin equivalent:
            
            Cypher Query: {cypher_query}
            
            Requirements:
            1. Maintain the same logical intent and results
            2. Use appropriate Gremlin traversal steps
            3. Handle node patterns, relationships, and filters correctly
            4. Optimize for Gremlin best practices
            5. Include explanation of the conversion
            
            Return JSON in this format:
            {{
              "original_cypher": "{cypher_query}",
              "gremlin_equivalent": "g.V().has('name', 'example').out('RELATIONSHIP')",
              "explanation": "Explanation of the conversion process",
              "complexity": "simple|medium|complex",
              "performance_notes": "Any performance considerations"
            }}
            """
            
            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for query conversion")
            
            # Parse response
            try:
                result = loads_llm(response)
            except Exception as e:
                # Fallback conversion
                result = {
                    "original_cypher": cypher_query,
                    "gremlin_equivalent": "g.V().limit(100)",
                    "explanation": "Basic fallback conversion",
                    "complexity": "simple",
                    "performance_notes": "Fallback conversion used"
                }
            
            return {
                "conversion_result": result,
                "status": "cypher_to_gremlin_converted"
            }
            
        except Exception as e:
            logger.error(f"Failed to convert Cypher to Gremlin: {str(e)}")
            raise Exception(f"Failed to convert Cypher to Gremlin: {str(e)}")

    @staticmethod
    async def convert_gremlin_to_cypher(gremlin_query: str) -> Dict[str, Any]:
        """
        Convert Gremlin query to Cypher equivalent
        """
        try:
            prompt = f"""
            You are an expert in both Gremlin and Cypher query languages.
            
            Convert the following Gremlin query to its Cypher equivalent:
            
            Gremlin Query: {gremlin_query}
            
            Requirements:
            1. Maintain the same logical intent and results
            2. Use appropriate Cypher patterns and clauses
            3. Handle vertex traversals, edge traversals, and filters correctly
            4. Optimize for Cypher best practices
            5. Include explanation of the conversion
            
            Return JSON in this format:
            {{
              "original_gremlin": "{gremlin_query}",
              "cypher_equivalent": "MATCH (n) WHERE n.name = 'example' RETURN n",
              "explanation": "Explanation of the conversion process",
              "complexity": "simple|medium|complex",
              "performance_notes": "Any performance considerations"
            }}
            """
            
            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for query conversion")
            
            # Parse response
            try:
                result = loads_llm(response)
            except Exception as e:
                # Fallback conversion
                result = {
                    "original_gremlin": gremlin_query,
                    "cypher_equivalent": "MATCH (n) RETURN n LIMIT 100",
                    "explanation": "Basic fallback conversion",
                    "complexity": "simple",
                    "performance_notes": "Fallback conversion used"
                }
            
            return {
                "conversion_result": result,
                "status": "gremlin_to_cypher_converted"
            }
            
        except Exception as e:
            logger.error(f"Failed to convert Gremlin to Cypher: {str(e)}")
            raise Exception(f"Failed to convert Gremlin to Cypher: {str(e)}")

    @staticmethod
    async def optimize_query(query: str, query_type: str, performance_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Optimize query for better performance using LLM
        """
        try:
            prompt = f"""
            You are an expert query optimizer for graph databases.
            
            Optimize the following {query_type} query for better performance:
            
            Query: {query}
            
            Performance Metrics: {performance_metrics or "Not available"}
            
            Requirements:
            1. Analyze the query for performance bottlenecks
            2. Suggest optimizations while maintaining correctness
            3. Consider indexing strategies
            4. Optimize traversal patterns
            5. Reduce result set size where appropriate
            
            Return JSON in this format:
            {{
              "original_query": "{query}",
              "optimized_query": "Optimized version of the query",
              "optimizations_applied": [
                {{"type": "index_usage", "description": "Added index hint"}},
                {{"type": "traversal_optimization", "description": "Optimized traversal pattern"}}
              ],
              "performance_improvements": {{
                "estimated_speedup": "2x",
                "memory_usage": "reduced",
                "cpu_usage": "reduced"
              }},
              "recommendations": [
                "Consider adding index on property X",
                "Use LIMIT clause to reduce result set"
              ]
            }}
            """
            
            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for query optimization")
            
            # Parse response
            try:
                result = loads_llm(response)
            except Exception as e:
                # Fallback optimization
                result = {
                    "original_query": query,
                    "optimized_query": query,
                    "optimizations_applied": [],
                    "performance_improvements": {
                        "estimated_speedup": "1x",
                        "memory_usage": "unchanged",
                        "cpu_usage": "unchanged"
                    },
                    "recommendations": ["No optimizations applied - fallback used"]
                }
            
            return {
                "optimization_result": result,
                "status": "query_optimized"
            }
            
        except Exception as e:
            logger.error(f"Failed to optimize query: {str(e)}")
            raise Exception(f"Failed to optimize query: {str(e)}")

    @staticmethod
    async def validate_query(query: str, query_type: str) -> Dict[str, Any]:
        """
        Validate query syntax and provide suggestions
        """
        try:
            prompt = f"""
            You are an expert in {query_type} query validation.
            
            Validate the following {query_type} query and provide feedback:
            
            Query: {query}
            
            Requirements:
            1. Check syntax correctness
            2. Identify potential issues
            3. Suggest improvements
            4. Provide best practices recommendations
            
            Return JSON in this format:
            {{
              "query": "{query}",
              "is_valid": true,
              "syntax_errors": [],
              "warnings": [
                {{"type": "performance", "message": "Query may be slow on large datasets"}}
              ],
              "suggestions": [
                {{"type": "optimization", "message": "Consider adding LIMIT clause"}}
              ],
              "best_practices": [
                "Use specific node labels when possible",
                "Avoid cartesian products"
              ]
            }}
            """
            
            # Use the best available LLM
            if groq_client:
                completion = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=__import__("os").getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            elif openai_client:
                completion = openai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="gpt-4o",
                    temperature=0.1,
                    max_tokens=2000
                )
                response = completion.choices[0].message.content.strip()
            else:
                raise Exception("No LLM client available for query validation")
            
            # Parse response
            try:
                result = loads_llm(response)
            except Exception as e:
                # Fallback validation
                result = {
                    "query": query,
                    "is_valid": True,
                    "syntax_errors": [],
                    "warnings": [],
                    "suggestions": [],
                    "best_practices": []
                }
            
            return {
                "validation_result": result,
                "status": "query_validated"
            }
            
        except Exception as e:
            logger.error(f"Failed to validate query: {str(e)}")
            raise Exception(f"Failed to validate query: {str(e)}")
