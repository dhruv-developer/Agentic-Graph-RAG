#!/usr/bin/env python3
"""
Development Utilities for Agentic GraphRAG
Provides various development and maintenance tools
"""

import os
import sys
import json
import asyncio
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
import subprocess

# Add the app directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from app.config import settings
from app.services.ontology_service import OntologyService
from app.services.entity_resolution import EnhancedEntityResolver
from app.agents.router import Router
from app.utils.logger import logger

class DevUtils:
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.app_dir = self.project_root / "app"
        
    async def warm_cache(self):
        """Warm up the cache with common queries"""
        print("🔥 Warming up cache...")
        
        common_queries = [
            "What is the main topic?",
            "Find all entities",
            "Show relationships",
            "What are the key concepts?",
            "Summarize the content"
        ]
        
        for query in common_queries:
            try:
                print(f"  - Warming cache for: '{query}'")
                await Router.route_query_async(query, top_k=5)
            except Exception as e:
                logger.warning(f"Failed to warm cache for '{query}': {str(e)}")
        
        print("✅ Cache warming completed")
    
    async def test_ontology_generation(self, sample_text: str = None):
        """Test ontology generation with sample text"""
        print("🧠 Testing ontology generation...")
        
        if not sample_text:
            sample_text = """
            Artificial Intelligence (AI) is a branch of computer science that aims to create 
            intelligent machines. Machine Learning (ML) is a subset of AI that enables computers 
            to learn without being explicitly programmed. Deep Learning is a subset of ML that 
            uses neural networks with multiple layers. Natural Language Processing (NLP) is 
            another AI field that focuses on the interaction between computers and human language.
            """
        
        try:
            ontology_service = OntologyService()
            ontology = await ontology_service.generate_ontology(sample_text, domain="AI")
            
            print("✅ Ontology generated successfully")
            print(f"  - Entities: {len(ontology.get('entities', []))}")
            print(f"  - Relationships: {len(ontology.get('relationships', []))}")
            print(f"  - Hierarchies: {len(ontology.get('hierarchies', []))}")
            
            return ontology
        except Exception as e:
            print(f"❌ Ontology generation failed: {str(e)}")
            return None
    
    async def test_entity_resolution(self, sample_entities: List[str] = None):
        """Test entity resolution with sample entities"""
        print("🔍 Testing entity resolution...")
        
        if not sample_entities:
            sample_entities = [
                "Artificial Intelligence",
                "AI",
                "Machine Learning", 
                "ML",
                "Deep Learning",
                "Neural Networks",
                "Natural Language Processing",
                "NLP"
            ]
        
        try:
            resolver = EnhancedEntityResolver()
            
            # Create sample mentions
            mentions = []
            for entity in sample_entities:
                mentions.append({
                    "original_text": entity,
                    "entity_type": "CONCEPT",
                    "context": "AI and machine learning concepts",
                    "confidence": 0.9
                })
            
            results = await resolver.resolve_entities_batch(mentions)
            
            print("✅ Entity resolution completed")
            print(f"  - Processed: {len(mentions)} mentions")
            print(f"  - Resolved: {len(results)} entities")
            
            return results
        except Exception as e:
            print(f"❌ Entity resolution failed: {str(e)}")
            return None
    
    async def test_agentic_router(self, test_queries: List[str] = None):
        """Test the agentic router with various query types"""
        print("🤖 Testing agentic router...")
        
        if not test_queries:
            test_queries = [
                "What is artificial intelligence?",
                "Find all AI-related concepts",
                "Show relationships between ML and AI",
                "What are the main topics in this document?",
                "Summarize the key points"
            ]
        
        results = []
        for query in test_queries:
            try:
                print(f"  - Testing query: '{query}'")
                result = await Router.route_query_async(query, top_k=5)
                results.append({
                    "query": query,
                    "success": True,
                    "result": result
                })
                print(f"    ✅ Success")
            except Exception as e:
                print(f"    ❌ Failed: {str(e)}")
                results.append({
                    "query": query,
                    "success": False,
                    "error": str(e)
                })
        
        successful = sum(1 for r in results if r["success"])
        print(f"✅ Router testing completed: {successful}/{len(test_queries)} successful")
        
        return results
    
    def check_configuration(self):
        """Check system configuration"""
        print("⚙️  Checking configuration...")
        
        config_status = {
            "api_keys": {},
            "services": {},
            "settings": {}
        }
        
        # Check API keys
        api_keys = {
            "GROQ_API_KEY": settings.GROQ_API_KEY,
            "OPENAI_API_KEY": settings.OPENAI_API_KEY,
            "ANTHROPIC_API_KEY": settings.ANTHROPIC_API_KEY
        }
        
        for key, value in api_keys.items():
            if value and value != f"your_{key.lower()}_here":
                config_status["api_keys"][key] = "✅ Configured"
            else:
                config_status["api_keys"][key] = "❌ Not configured"
        
        # Check service settings
        services = {
            "MongoDB": settings.MONGO_URI,
            "Neo4j": settings.NEO4J_URI,
            "Redis": settings.REDIS_HOST,
            "Qdrant": settings.QDRANT_HOST
        }
        
        for service, setting in services.items():
            if setting:
                config_status["services"][service] = "✅ Configured"
            else:
                config_status["services"][service] = "❌ Not configured"
        
        # Check other settings
        config_status["settings"] = {
            "Embedding Model": settings.EMBEDDING_MODEL,
            "Embedding Dimension": settings.EMBEDDING_DIMENSION,
            "Graph DB Type": settings.GRAPH_DB_TYPE
        }
        
        return config_status
    
    def generate_sample_data(self, output_file: str = "sample_data.json"):
        """Generate sample data for testing"""
        print("📊 Generating sample data...")
        
        sample_data = {
            "documents": [
                {
                    "id": "doc_1",
                    "title": "Introduction to Artificial Intelligence",
                    "content": "Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines. Machine Learning (ML) is a subset of AI that enables computers to learn without being explicitly programmed.",
                    "metadata": {
                        "source": "textbook",
                        "domain": "AI",
                        "difficulty": "beginner"
                    }
                },
                {
                    "id": "doc_2", 
                    "title": "Deep Learning Fundamentals",
                    "content": "Deep Learning is a subset of Machine Learning that uses neural networks with multiple layers. It has revolutionized fields like computer vision and natural language processing.",
                    "metadata": {
                        "source": "research_paper",
                        "domain": "AI",
                        "difficulty": "intermediate"
                    }
                }
            ],
            "queries": [
                "What is artificial intelligence?",
                "How does machine learning work?",
                "What are neural networks?",
                "Explain deep learning",
                "What is the relationship between AI and ML?"
            ],
            "expected_entities": [
                "Artificial Intelligence",
                "Machine Learning", 
                "Deep Learning",
                "Neural Networks",
                "Computer Vision",
                "Natural Language Processing"
            ]
        }
        
        output_path = self.project_root / output_file
        with open(output_path, "w") as f:
            json.dump(sample_data, f, indent=2)
        
        print(f"✅ Sample data generated: {output_path}")
        return sample_data
    
    def run_benchmark(self, benchmark_type: str = "all"):
        """Run performance benchmarks"""
        print(f"🏃 Running {benchmark_type} benchmarks...")
        
        benchmark_script = self.project_root / "scripts" / "run_benchmark.py"
        if benchmark_script.exists():
            try:
                result = subprocess.run([
                    sys.executable, str(benchmark_script), "--type", benchmark_type
                ], capture_output=True, text=True)
                
                if result.returncode == 0:
                    print("✅ Benchmark completed successfully")
                    print(result.stdout)
                else:
                    print("❌ Benchmark failed")
                    print(result.stderr)
            except Exception as e:
                print(f"❌ Benchmark execution failed: {str(e)}")
        else:
            print("⚠️  Benchmark script not found")
    
    def cleanup_data(self, confirm: bool = False):
        """Clean up test data and caches"""
        if not confirm:
            response = input("⚠️  This will delete all test data and caches. Continue? (y/N): ")
            if response.lower() != 'y':
                print("❌ Cleanup cancelled")
                return
        
        print("🧹 Cleaning up data...")
        
        # Clean up directories
        cleanup_dirs = [
            "data/test",
            "logs",
            "cache",
            ".pytest_cache",
            "htmlcov"
        ]
        
        for dir_name in cleanup_dirs:
            dir_path = self.project_root / dir_name
            if dir_path.exists():
                import shutil
                shutil.rmtree(dir_path)
                print(f"  - Removed: {dir_name}")
        
        # Clean up files
        cleanup_files = [
            "test_report.txt",
            "coverage.json",
            "sample_data.json"
        ]
        
        for file_name in cleanup_files:
            file_path = self.project_root / file_name
            if file_path.exists():
                file_path.unlink()
                print(f"  - Removed: {file_name}")
        
        print("✅ Cleanup completed")
    
    def show_status(self):
        """Show system status"""
        print("📊 System Status")
        print("=" * 50)
        
        # Configuration status
        config = self.check_configuration()
        
        print("\n🔑 API Keys:")
        for key, status in config["api_keys"].items():
            print(f"  {key}: {status}")
        
        print("\n🖥️  Services:")
        for service, status in config["services"].items():
            print(f"  {service}: {status}")
        
        print("\n⚙️  Settings:")
        for setting, value in config["settings"].items():
            print(f"  {setting}: {value}")
        
        # Check if services are running
        print("\n🔍 Service Health:")
        try:
            import requests
            services = {
                "Neo4j": "http://localhost:7474",
                "Qdrant": "http://localhost:6333/health"
            }
            
            for service, url in services.items():
                try:
                    response = requests.get(url, timeout=5)
                    if response.status_code == 200:
                        print(f"  {service}: ✅ Running")
                    else:
                        print(f"  {service}: ⚠️  Responding (status: {response.status_code})")
                except Exception:
                    print(f"  {service}: ❌ Not responding")
        except ImportError:
            print("  (requests not available for health checks)")

async def main():
    parser = argparse.ArgumentParser(description="Agentic GraphRAG Development Utilities")
    parser.add_argument("command", choices=[
        "warm-cache", "test-ontology", "test-entities", "test-router",
        "check-config", "generate-data", "benchmark", "cleanup", "status"
    ], help="Command to run")
    parser.add_argument("--text", type=str, help="Sample text for ontology testing")
    parser.add_argument("--entities", nargs="+", help="Sample entities for testing")
    parser.add_argument("--queries", nargs="+", help="Sample queries for testing")
    parser.add_argument("--output", type=str, help="Output file for generated data")
    parser.add_argument("--type", type=str, default="all", help="Benchmark type")
    parser.add_argument("--confirm", action="store_true", help="Confirm destructive operations")
    
    args = parser.parse_args()
    
    utils = DevUtils()
    
    if args.command == "warm-cache":
        await utils.warm_cache()
    elif args.command == "test-ontology":
        await utils.test_ontology_generation(args.text)
    elif args.command == "test-entities":
        await utils.test_entity_resolution(args.entities)
    elif args.command == "test-router":
        await utils.test_agentic_router(args.queries)
    elif args.command == "check-config":
        config = utils.check_configuration()
        print(json.dumps(config, indent=2))
    elif args.command == "generate-data":
        utils.generate_sample_data(args.output)
    elif args.command == "benchmark":
        utils.run_benchmark(args.type)
    elif args.command == "cleanup":
        utils.cleanup_data(args.confirm)
    elif args.command == "status":
        utils.show_status()

if __name__ == "__main__":
    asyncio.run(main())
