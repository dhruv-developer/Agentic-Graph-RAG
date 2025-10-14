from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
import json
import logging
from neo4j import GraphDatabase
import boto3
from gremlin_python.driver import client, protocol, serializer
from gremlin_python.driver.protocol import GremlinServerError
import asyncio
from app.config import settings

logger = logging.getLogger("graph_database_interface")

class GraphDatabaseInterface(ABC):
    """Abstract interface for graph database operations"""
    
    @abstractmethod
    async def create_entity(self, entity_id: str, entity_data: Dict[str, Any]) -> bool:
        """Create a new entity in the graph"""
        pass
    
    @abstractmethod
    async def create_relationship(self, source_id: str, target_id: str, 
                                relationship_type: str, properties: Dict[str, Any] = None) -> bool:
        """Create a relationship between entities"""
        pass
    
    @abstractmethod
    async def query_entities(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Query entities using database-specific query language"""
        pass
    
    @abstractmethod
    async def query_relationships(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Query relationships using database-specific query language"""
        pass
    
    @abstractmethod
    async def update_entity(self, entity_id: str, updates: Dict[str, Any]) -> bool:
        """Update entity properties"""
        pass
    
    @abstractmethod
    async def delete_entity(self, entity_id: str) -> bool:
        """Delete an entity and its relationships"""
        pass
    
    @abstractmethod
    async def get_entity_neighbors(self, entity_id: str, relationship_types: List[str] = None) -> List[Dict[str, Any]]:
        """Get neighboring entities"""
        pass
    
    @abstractmethod
    async def execute_cypher(self, cypher_query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Execute Cypher query (Neo4j) or convert to equivalent"""
        pass
    
    @abstractmethod
    async def execute_gremlin(self, gremlin_query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Execute Gremlin query (Neptune) or convert to equivalent"""
        pass

class Neo4jInterface(GraphDatabaseInterface):
    """Neo4j implementation of graph database interface"""
    
    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
        )
    
    async def create_entity(self, entity_id: str, entity_data: Dict[str, Any]) -> bool:
        """Create entity in Neo4j"""
        try:
            with self.driver.session() as session:
                result = session.run(
                    "MERGE (e:Entity {entity_id: $entity_id}) SET e += $properties RETURN e",
                    entity_id=entity_id,
                    properties=entity_data
                )
                return result.single() is not None
        except Exception as e:
            logger.error(f"Failed to create entity in Neo4j: {str(e)}")
            return False
    
    async def create_relationship(self, source_id: str, target_id: str, 
                                relationship_type: str, properties: Dict[str, Any] = None) -> bool:
        """Create relationship in Neo4j"""
        try:
            with self.driver.session() as session:
                result = session.run(
                    """
                    MATCH (a:Entity {entity_id: $source_id}), (b:Entity {entity_id: $target_id})
                    MERGE (a)-[r:RELATION {type: $rel_type}]->(b)
                    SET r += $properties
                    RETURN r
                    """,
                    source_id=source_id,
                    target_id=target_id,
                    rel_type=relationship_type,
                    properties=properties or {}
                )
                return result.single() is not None
        except Exception as e:
            logger.error(f"Failed to create relationship in Neo4j: {str(e)}")
            return False
    
    async def query_entities(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Query entities using Cypher"""
        try:
            with self.driver.session() as session:
                result = session.run(query, parameters or {})
                return [dict(record) for record in result]
        except Exception as e:
            logger.error(f"Failed to query entities in Neo4j: {str(e)}")
            return []
    
    async def query_relationships(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Query relationships using Cypher"""
        try:
            with self.driver.session() as session:
                result = session.run(query, parameters or {})
                return [dict(record) for record in result]
        except Exception as e:
            logger.error(f"Failed to query relationships in Neo4j: {str(e)}")
            return []
    
    async def update_entity(self, entity_id: str, updates: Dict[str, Any]) -> bool:
        """Update entity in Neo4j"""
        try:
            with self.driver.session() as session:
                result = session.run(
                    "MATCH (e:Entity {entity_id: $entity_id}) SET e += $updates RETURN e",
                    entity_id=entity_id,
                    updates=updates
                )
                return result.single() is not None
        except Exception as e:
            logger.error(f"Failed to update entity in Neo4j: {str(e)}")
            return False
    
    async def delete_entity(self, entity_id: str) -> bool:
        """Delete entity in Neo4j"""
        try:
            with self.driver.session() as session:
                result = session.run(
                    "MATCH (e:Entity {entity_id: $entity_id}) DETACH DELETE e RETURN count(e) as deleted",
                    entity_id=entity_id
                )
                return result.single()["deleted"] > 0
        except Exception as e:
            logger.error(f"Failed to delete entity in Neo4j: {str(e)}")
            return False
    
    async def get_entity_neighbors(self, entity_id: str, relationship_types: List[str] = None) -> List[Dict[str, Any]]:
        """Get neighboring entities in Neo4j"""
        try:
            rel_filter = ""
            if relationship_types:
                rel_filter = f"WHERE type(r) IN {relationship_types}"
            
            query = f"""
            MATCH (e:Entity {{entity_id: $entity_id}})-[r]-(neighbor:Entity)
            {rel_filter}
            RETURN neighbor, type(r) as relationship_type, r
            """
            
            with self.driver.session() as session:
                result = session.run(query, entity_id=entity_id)
                return [dict(record) for record in result]
        except Exception as e:
            logger.error(f"Failed to get neighbors in Neo4j: {str(e)}")
            return []
    
    async def execute_cypher(self, cypher_query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Execute Cypher query directly"""
        try:
            with self.driver.session() as session:
                result = session.run(cypher_query, parameters or {})
                return [dict(record) for record in result]
        except Exception as e:
            logger.error(f"Failed to execute Cypher query: {str(e)}")
            return []
    
    async def execute_gremlin(self, gremlin_query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Convert Gremlin to Cypher and execute"""
        try:
            # Simple Gremlin to Cypher conversion (basic patterns)
            cypher_query = self._gremlin_to_cypher(gremlin_query)
            return await self.execute_cypher(cypher_query, parameters)
        except Exception as e:
            logger.error(f"Failed to execute Gremlin query: {str(e)}")
            return []
    
    def _gremlin_to_cypher(self, gremlin_query: str) -> str:
        """Convert basic Gremlin patterns to Cypher"""
        # This is a simplified conversion - in production, you'd want a more comprehensive converter
        if "g.V()" in gremlin_query:
            return "MATCH (n) RETURN n"
        elif "g.E()" in gremlin_query:
            return "MATCH ()-[r]->() RETURN r"
        else:
            return "MATCH (n) RETURN n LIMIT 100"

class NeptuneInterface(GraphDatabaseInterface):
    """AWS Neptune implementation of graph database interface"""
    
    def __init__(self):
        self.endpoint = settings.NEPTUNE_ENDPOINT
        self.region = settings.AWS_REGION
        self.gremlin_client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Gremlin client for Neptune"""
        try:
            self.gremlin_client = client.Client(
                f'wss://{self.endpoint}:8182/gremlin',
                'g',
                message_serializer=serializer.GraphSONMessageSerializer()
            )
        except Exception as e:
            logger.error(f"Failed to initialize Neptune client: {str(e)}")
    
    async def create_entity(self, entity_id: str, entity_data: Dict[str, Any]) -> bool:
        """Create entity in Neptune"""
        try:
            if not self.gremlin_client:
                return False
            
            # Convert entity_data to Gremlin properties
            properties = []
            for key, value in entity_data.items():
                if isinstance(value, str):
                    properties.append(f".property('{key}', '{value}')")
                else:
                    properties.append(f".property('{key}', {json.dumps(value)})")
            
            gremlin_query = f"g.addV('Entity').property('entity_id', '{entity_id}'){''.join(properties)}"
            
            result = self.gremlin_client.submit(gremlin_query).all().result()
            return len(result) > 0
        except Exception as e:
            logger.error(f"Failed to create entity in Neptune: {str(e)}")
            return False
    
    async def create_relationship(self, source_id: str, target_id: str, 
                                relationship_type: str, properties: Dict[str, Any] = None) -> bool:
        """Create relationship in Neptune"""
        try:
            if not self.gremlin_client:
                return False
            
            # Build property string
            prop_string = ""
            if properties:
                for key, value in properties.items():
                    if isinstance(value, str):
                        prop_string += f".property('{key}', '{value}')"
                    else:
                        prop_string += f".property('{key}', {json.dumps(value)})"
            
            gremlin_query = f"""
            g.V().has('entity_id', '{source_id}').addE('{relationship_type}')
            .to(g.V().has('entity_id', '{target_id}')){prop_string}
            """
            
            result = self.gremlin_client.submit(gremlin_query).all().result()
            return len(result) > 0
        except Exception as e:
            logger.error(f"Failed to create relationship in Neptune: {str(e)}")
            return False
    
    async def query_entities(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Query entities using Gremlin"""
        try:
            if not self.gremlin_client:
                return []
            
            result = self.gremlin_client.submit(query).all().result()
            return [self._gremlin_to_dict(item) for item in result]
        except Exception as e:
            logger.error(f"Failed to query entities in Neptune: {str(e)}")
            return []
    
    async def query_relationships(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Query relationships using Gremlin"""
        try:
            if not self.gremlin_client:
                return []
            
            result = self.gremlin_client.submit(query).all().result()
            return [self._gremlin_to_dict(item) for item in result]
        except Exception as e:
            logger.error(f"Failed to query relationships in Neptune: {str(e)}")
            return []
    
    async def update_entity(self, entity_id: str, updates: Dict[str, Any]) -> bool:
        """Update entity in Neptune"""
        try:
            if not self.gremlin_client:
                return False
            
            # Build update properties
            update_props = []
            for key, value in updates.items():
                if isinstance(value, str):
                    update_props.append(f".property('{key}', '{value}')")
                else:
                    update_props.append(f".property('{key}', {json.dumps(value)})")
            
            gremlin_query = f"g.V().has('entity_id', '{entity_id}'){''.join(update_props)}"
            
            result = self.gremlin_client.submit(gremlin_query).all().result()
            return len(result) > 0
        except Exception as e:
            logger.error(f"Failed to update entity in Neptune: {str(e)}")
            return False
    
    async def delete_entity(self, entity_id: str) -> bool:
        """Delete entity in Neptune"""
        try:
            if not self.gremlin_client:
                return False
            
            gremlin_query = f"g.V().has('entity_id', '{entity_id}').drop()"
            
            result = self.gremlin_client.submit(gremlin_query).all().result()
            return True  # Gremlin drop() doesn't return count
        except Exception as e:
            logger.error(f"Failed to delete entity in Neptune: {str(e)}")
            return False
    
    async def get_entity_neighbors(self, entity_id: str, relationship_types: List[str] = None) -> List[Dict[str, Any]]:
        """Get neighboring entities in Neptune"""
        try:
            if not self.gremlin_client:
                return []
            
            rel_filter = ""
            if relationship_types:
                rel_types_str = "', '".join(relationship_types)
                rel_filter = f".hasLabel('{rel_types_str}')"
            
            gremlin_query = f"g.V().has('entity_id', '{entity_id}').bothE(){rel_filter}.otherV()"
            
            result = self.gremlin_client.submit(gremlin_query).all().result()
            return [self._gremlin_to_dict(item) for item in result]
        except Exception as e:
            logger.error(f"Failed to get neighbors in Neptune: {str(e)}")
            return []
    
    async def execute_cypher(self, cypher_query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Convert Cypher to Gremlin and execute"""
        try:
            gremlin_query = self._cypher_to_gremlin(cypher_query)
            return await self.query_entities(gremlin_query, parameters)
        except Exception as e:
            logger.error(f"Failed to execute Cypher query: {str(e)}")
            return []
    
    async def execute_gremlin(self, gremlin_query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Execute Gremlin query directly"""
        try:
            if not self.gremlin_client:
                return []
            
            result = self.gremlin_client.submit(gremlin_query).all().result()
            return [self._gremlin_to_dict(item) for item in result]
        except Exception as e:
            logger.error(f"Failed to execute Gremlin query: {str(e)}")
            return []
    
    def _cypher_to_gremlin(self, cypher_query: str) -> str:
        """Convert basic Cypher patterns to Gremlin"""
        # This is a simplified conversion - in production, you'd want a more comprehensive converter
        if "MATCH (n) RETURN n" in cypher_query:
            return "g.V()"
        elif "MATCH ()-[r]->() RETURN r" in cypher_query:
            return "g.E()"
        else:
            return "g.V().limit(100)"
    
    def _gremlin_to_dict(self, gremlin_item) -> Dict[str, Any]:
        """Convert Gremlin result to dictionary"""
        try:
            if hasattr(gremlin_item, 'properties'):
                result = {}
                for key, value in gremlin_item.properties.items():
                    result[key] = value
                return result
            else:
                return {"value": str(gremlin_item)}
        except Exception:
            return {"value": str(gremlin_item)}

class GraphDatabaseFactory:
    """Factory for creating graph database interfaces"""
    
    @staticmethod
    def create_interface(db_type: str = None) -> GraphDatabaseInterface:
        """Create appropriate graph database interface"""
        if db_type is None:
            db_type = settings.GRAPH_DB_TYPE
        
        if db_type.lower() == "neo4j":
            return Neo4jInterface()
        elif db_type.lower() == "neptune":
            return NeptuneInterface()
        else:
            raise ValueError(f"Unsupported graph database type: {db_type}")

# Global instance
graph_db = GraphDatabaseFactory.create_interface()
