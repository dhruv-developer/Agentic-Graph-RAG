"""
Enhanced test suite for Agentic GraphRAG features
"""

import pytest
import asyncio
import json
from unittest.mock import Mock, patch, AsyncMock
from typing import Dict, List, Any

from app.services.ontology_service import OntologyService
from app.services.entity_resolution import EnhancedEntityResolver, resolve_and_merge_entities_enhanced
from app.services.query_generation_service import QueryGenerationService
from app.services.graph_database_interface import GraphDatabaseFactory, Neo4jInterface, NeptuneInterface
from app.agents.router import ParserAgent, PlannerAgent, Router, ReasoningEngine

class TestOntologyService:
    """Test enhanced ontology service functionality"""
    
    @pytest.mark.asyncio
    async def test_generate_ontology_with_domain(self):
        """Test ontology generation with domain context"""
        with patch('app.services.ontology_service.groq_client') as mock_groq:
            mock_response = Mock()
            mock_response.choices[0].message.content = json.dumps({
                "entities": [
                    {"name": "John Doe", "type": "Person", "properties": {"age": 30}, "confidence": 0.9}
                ],
                "relationships": [
                    {"source": "John Doe", "target": "Company", "relation": "works_for", "confidence": 0.8}
                ],
                "hierarchies": [],
                "domain_concepts": [],
                "metadata": {"domain": "business", "complexity_score": 0.7}
            })
            mock_groq.chat.completions.create.return_value = mock_response
            
            result = await OntologyService.generate_ontology(
                doc_id="test_doc",
                text="John Doe works for a technology company.",
                domain="business"
            )
            
            assert result["status"] == "ontology_generated"
            assert "ontology_id" in result
            assert len(result["ontology"]["entities"]) > 0
    
    @pytest.mark.asyncio
    async def test_refine_ontology_with_llm(self):
        """Test LLM-powered ontology refinement"""
        with patch('app.services.ontology_service.mongo_db') as mock_db:
            mock_db.ontology.find_one.return_value = {
                "_id": "test_ontology",
                "ontology": {
                    "entities": [{"name": "Test Entity", "type": "Entity"}],
                    "relationships": [],
                    "hierarchies": []
                }
            }
            
            with patch('app.services.ontology_service.groq_client') as mock_groq:
                mock_response = Mock()
                mock_response.choices[0].message.content = json.dumps({
                    "entities": [
                        {"name": "Test Entity", "type": "Entity", "properties": {"refined": True}}
                    ],
                    "relationships": [],
                    "hierarchies": []
                })
                mock_groq.chat.completions.create.return_value = mock_response
                
                result = await OntologyService.refine_ontology_with_llm(
                    ontology_id="test_ontology",
                    refinement_request="Add more properties to entities"
                )
                
                assert result["status"] == "ontology_refined"
                assert "refined_ontology" in result
    
    @pytest.mark.asyncio
    async def test_validate_ontology_with_llm(self):
        """Test LLM-powered ontology validation"""
        with patch('app.services.ontology_service.mongo_db') as mock_db:
            mock_db.ontology.find_one.return_value = {
                "_id": "test_ontology",
                "ontology": {
                    "entities": [{"name": "Test Entity", "type": "Entity"}],
                    "relationships": [],
                    "hierarchies": []
                }
            }
            
            with patch('app.services.ontology_service.groq_client') as mock_groq:
                mock_response = Mock()
                mock_response.choices[0].message.content = json.dumps({
                    "quality_score": 85,
                    "issues": [],
                    "suggestions": [],
                    "completeness": {"entity_coverage": 0.8},
                    "consistency": {"naming_consistency": 0.9}
                })
                mock_groq.chat.completions.create.return_value = mock_response
                
                result = await OntologyService.validate_ontology_with_llm("test_ontology")
                
                assert result["status"] == "ontology_validated"
                assert "validation_results" in result
                assert result["validation_results"]["quality_score"] == 85

class TestEnhancedEntityResolver:
    """Test enhanced entity resolution functionality"""
    
    @pytest.mark.asyncio
    async def test_resolve_entities_batch(self):
        """Test batch entity resolution"""
        resolver = EnhancedEntityResolver()
        
        mentions = [
            {"text": "John Smith", "type": "Person", "confidence": 0.9},
            {"text": "Microsoft Corp", "type": "Organization", "confidence": 0.8}
        ]
        
        with patch.object(resolver, '_preprocess_mentions') as mock_preprocess:
            mock_preprocess.return_value = [
                {"original_text": "John Smith", "normalized_text": "john smith", "entity_type": "Person"},
                {"original_text": "Microsoft Corp", "normalized_text": "microsoft corp", "entity_type": "Organization"}
            ]
            
            with patch.object(resolver, '_get_embeddings_batch') as mock_embeddings:
                mock_embeddings.return_value = [[0.1, 0.2], [0.3, 0.4]]
                
                with patch.object(resolver, '_resolve_batch') as mock_resolve:
                    mock_resolve.return_value = []
                    
                    results = await resolver.resolve_entities_batch(mentions, "test_doc", "business")
                    
                    assert len(results) == 0  # Mock returns empty list
                    mock_preprocess.assert_called_once()
                    mock_embeddings.assert_called_once()
    
    def test_advanced_normalize(self):
        """Test advanced text normalization"""
        resolver = EnhancedEntityResolver()
        
        test_cases = [
            ("  John   Smith  ", "John Smith"),
            ("Mr. John Smith", "John Smith"),
            ("Microsoft & Co.", "Microsoft and Co."),
            ("Dr. Jane Doe", "Jane Doe")
        ]
        
        for input_text, expected in test_cases:
            result = resolver._advanced_normalize(input_text)
            assert result == expected
    
    def test_domain_weights(self):
        """Test domain-specific weighting"""
        resolver = EnhancedEntityResolver()
        
        # Test different entity types have different weights
        person_weights = resolver.domain_weights["Person"]
        org_weights = resolver.domain_weights["Organization"]
        
        assert person_weights["fuzzy"] == 0.4
        assert org_weights["embedding"] == 0.5
        assert person_weights != org_weights

class TestQueryGenerationService:
    """Test query generation service functionality"""
    
    @pytest.mark.asyncio
    async def test_generate_cypher_from_natural_language(self):
        """Test Cypher query generation from natural language"""
        with patch('app.services.query_generation_service.groq_client') as mock_groq:
            mock_response = Mock()
            mock_response.choices[0].message.content = json.dumps({
                "cypher_query": "MATCH (n:Person) WHERE n.name CONTAINS $search RETURN n",
                "parameters": {"search": "John"},
                "explanation": "Find persons with names containing John",
                "query_type": "entity_search",
                "complexity": "simple",
                "estimated_performance": "fast"
            })
            mock_groq.chat.completions.create.return_value = mock_response
            
            result = await QueryGenerationService.generate_cypher_from_natural_language(
                query="Find people named John",
                ontology_context={"entities": [{"name": "Person", "type": "Entity"}]},
                domain="business"
            )
            
            assert result["status"] == "cypher_generated"
            assert "cypher_query" in result["generated_cypher"]
            assert result["generated_cypher"]["query_type"] == "entity_search"
    
    @pytest.mark.asyncio
    async def test_generate_gremlin_from_natural_language(self):
        """Test Gremlin query generation from natural language"""
        with patch('app.services.query_generation_service.groq_client') as mock_groq:
            mock_response = Mock()
            mock_response.choices[0].message.content = json.dumps({
                "gremlin_query": "g.V().has('name', textContains('John'))",
                "parameters": {"search": "John"},
                "explanation": "Find vertices with names containing John",
                "query_type": "vertex_search",
                "complexity": "simple",
                "estimated_performance": "fast"
            })
            mock_groq.chat.completions.create.return_value = mock_response
            
            result = await QueryGenerationService.generate_gremlin_from_natural_language(
                query="Find people named John"
            )
            
            assert result["status"] == "gremlin_generated"
            assert "gremlin_query" in result["generated_gremlin"]
    
    @pytest.mark.asyncio
    async def test_convert_cypher_to_gremlin(self):
        """Test Cypher to Gremlin conversion"""
        with patch('app.services.query_generation_service.groq_client') as mock_groq:
            mock_response = Mock()
            mock_response.choices[0].message.content = json.dumps({
                "original_cypher": "MATCH (n) RETURN n",
                "gremlin_equivalent": "g.V()",
                "explanation": "Converted MATCH to g.V()",
                "complexity": "simple",
                "performance_notes": "Direct conversion"
            })
            mock_groq.chat.completions.create.return_value = mock_response
            
            result = await QueryGenerationService.convert_cypher_to_gremlin("MATCH (n) RETURN n")
            
            assert result["status"] == "cypher_to_gremlin_converted"
            assert "gremlin_equivalent" in result["conversion_result"]

class TestGraphDatabaseInterface:
    """Test graph database interface functionality"""
    
    def test_graph_database_factory(self):
        """Test graph database factory"""
        # Test Neo4j interface creation
        neo4j_interface = GraphDatabaseFactory.create_interface("neo4j")
        assert isinstance(neo4j_interface, Neo4jInterface)
        
        # Test Neptune interface creation
        neptune_interface = GraphDatabaseFactory.create_interface("neptune")
        assert isinstance(neptune_interface, NeptuneInterface)
        
        # Test invalid type
        with pytest.raises(ValueError):
            GraphDatabaseFactory.create_interface("invalid")
    
    @pytest.mark.asyncio
    async def test_neo4j_interface(self):
        """Test Neo4j interface methods"""
        with patch('app.services.graph_database_interface.neo4j_driver') as mock_driver:
            mock_session = Mock()
            mock_driver.session.return_value.__enter__.return_value = mock_session
            
            interface = Neo4jInterface()
            
            # Test create_entity
            mock_session.run.return_value.single.return_value = Mock()
            result = await interface.create_entity("test_id", {"name": "Test Entity"})
            assert result is True
            
            # Test create_relationship
            result = await interface.create_relationship("id1", "id2", "RELATED", {"type": "test"})
            assert result is True
    
    def test_gremlin_to_cypher_conversion(self):
        """Test Gremlin to Cypher conversion"""
        interface = Neo4jInterface()
        
        test_cases = [
            ("g.V()", "MATCH (n) RETURN n"),
            ("g.E()", "MATCH ()-[r]->() RETURN r"),
            ("unknown", "MATCH (n) RETURN n LIMIT 100")
        ]
        
        for gremlin, expected_cypher in test_cases:
            result = interface._gremlin_to_cypher(gremlin)
            assert result == expected_cypher

class TestAgenticRouter:
    """Test enhanced agentic router functionality"""
    
    @pytest.mark.asyncio
    async def test_parser_agent_analyze_query(self):
        """Test enhanced query analysis"""
        with patch('app.agents.router.settings.GROQ_API_KEY', 'test_key'):
            with patch('app.agents.router.Groq') as mock_groq_class:
                mock_groq = Mock()
                mock_groq_class.return_value = mock_groq
                
                mock_response = Mock()
                mock_response.choices[0].message.content = json.dumps({
                    "intent": "semantic",
                    "complexity": "simple",
                    "entities": [{"name": "John", "type": "Person", "confidence": 0.9}],
                    "relationships": [],
                    "filters": {},
                    "reasoning_steps": ["Step 1: Identify entities"],
                    "recommended_tools": ["vector_search"],
                    "estimated_processing_time": "fast",
                    "confidence_score": 0.8
                })
                mock_groq.chat.completions.create.return_value = mock_response
                
                result = await ParserAgent.analyze_query("Find information about John")
                
                assert result["intent"] == "semantic"
                assert result["complexity"] == "simple"
                assert len(result["entities"]) > 0
                assert "query_length" in result
    
    @pytest.mark.asyncio
    async def test_planner_agent_create_execution_plan(self):
        """Test execution plan creation"""
        analysis = {
            "intent": "hybrid",
            "complexity": "medium",
            "entities": [{"name": "John", "type": "Person"}],
            "relationships": [{"source": "John", "target": "Company", "relation": "works_for"}],
            "recommended_tools": ["vector_search", "graph_traversal"],
            "estimated_processing_time": "medium",
            "confidence_score": 0.8
        }
        
        plan = await PlannerAgent.create_execution_plan(analysis)
        
        assert plan["execution_mode"] == "hybrid"
        assert plan["complexity"] == "medium"
        assert plan["parallel_execution"] is True
        assert len(plan["steps"]) > 0
        assert len(plan["reasoning_chain"]) > 0
    
    @pytest.mark.asyncio
    async def test_reasoning_engine_multi_step_reasoning(self):
        """Test multi-step reasoning"""
        with patch('app.agents.router.settings.GROQ_API_KEY', 'test_key'):
            with patch('app.agents.router.Groq') as mock_groq_class:
                mock_groq = Mock()
                mock_groq_class.return_value = mock_groq
                
                mock_response = Mock()
                mock_response.choices[0].message.content = json.dumps({
                    "step": 1,
                    "reasoning": "Analyzing query context",
                    "insights": ["Found relevant entities"],
                    "confidence": 0.8,
                    "needs_more_info": False,
                    "updated_context": []
                })
                mock_groq.chat.completions.create.return_value = mock_response
                
                context = [{"type": "vector", "content": "Test content"}]
                result = await ReasoningEngine.perform_multi_step_reasoning(
                    query="Test query",
                    context=context,
                    max_steps=2
                )
                
                assert len(result["reasoning_steps"]) > 0
                assert result["total_steps"] > 0
                assert "confidence" in result
    
    @pytest.mark.asyncio
    async def test_router_stream_query_response(self):
        """Test streaming query response"""
        with patch('app.agents.router.ParserAgent.analyze_query') as mock_analyze:
            mock_analyze.return_value = {
                "intent": "semantic",
                "complexity": "simple",
                "entities": [],
                "relationships": [],
                "recommended_tools": ["vector_search"]
            }
            
            with patch('app.agents.router.PlannerAgent.create_execution_plan') as mock_plan:
                mock_plan.return_value = {
                    "steps": [{"type": "vector_search", "parameters": {}}],
                    "parallel_execution": False,
                    "iterative_refinement": False
                }
                
                with patch('app.agents.router.Router._execute_plan') as mock_execute:
                    mock_execute.return_value = {
                        "vector": [],
                        "graph": [],
                        "filters": [],
                        "final_context": []
                    }
                    
                    chunks = []
                    async for chunk in Router.stream_query_response("test query"):
                        chunks.append(chunk)
                    
                    assert len(chunks) > 0
                    assert any(chunk["type"] == "analysis" for chunk in chunks)
                    assert any(chunk["type"] == "plan" for chunk in chunks)

class TestIntegration:
    """Integration tests for the complete system"""
    
    @pytest.mark.asyncio
    async def test_end_to_end_ontology_generation_and_query(self):
        """Test complete workflow from ontology generation to querying"""
        # This would be a comprehensive integration test
        # For now, we'll test the components work together
        
        # Test ontology generation
        with patch('app.services.ontology_service.groq_client') as mock_groq:
            mock_response = Mock()
            mock_response.choices[0].message.content = json.dumps({
                "entities": [{"name": "Test Entity", "type": "Entity"}],
                "relationships": [],
                "hierarchies": [],
                "domain_concepts": [],
                "metadata": {"domain": "test"}
            })
            mock_groq.chat.completions.create.return_value = mock_response
            
            ontology_result = await OntologyService.generate_ontology(
                doc_id="test_doc",
                text="Test document content",
                domain="test"
            )
            
            assert ontology_result["status"] == "ontology_generated"
        
        # Test query generation
        with patch('app.services.query_generation_service.groq_client') as mock_groq:
            mock_response = Mock()
            mock_response.choices[0].message.content = json.dumps({
                "cypher_query": "MATCH (n) RETURN n",
                "parameters": {},
                "explanation": "Test query",
                "query_type": "entity_search",
                "complexity": "simple",
                "estimated_performance": "fast"
            })
            mock_groq.chat.completions.create.return_value = mock_response
            
            query_result = await QueryGenerationService.generate_cypher_from_natural_language(
                query="Find all entities"
            )
            
            assert query_result["status"] == "cypher_generated"
    
    @pytest.mark.asyncio
    async def test_entity_resolution_integration(self):
        """Test entity resolution integration"""
        mentions = [
            {"text": "John Smith", "type": "Person", "confidence": 0.9}
        ]
        
        # Test enhanced resolution
        with patch('app.services.entity_resolution.enhanced_resolver') as mock_resolver:
            mock_resolver.resolve_entities_batch = AsyncMock(return_value=[])
            
            result = await resolve_and_merge_entities_enhanced(mentions, "test_doc", "business")
            
            assert isinstance(result, list)
            mock_resolver.resolve_entities_batch.assert_called_once()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
