import os
from dotenv import load_dotenv
from pymongo import MongoClient
from neo4j import GraphDatabase
import redis
from qdrant_client import QdrantClient
from qdrant_client.http import models

# Load environment variables from .env
load_dotenv()


class Settings:
    # FastAPI
    FASTAPI_HOST: str = os.getenv("FASTAPI_HOST", "0.0.0.0")
    FASTAPI_PORT: int = int(os.getenv("FASTAPI_PORT", 8000))

    # MongoDB
    MONGO_URI: str = os.getenv("MONGO_URI")
    MONGO_DB: str = os.getenv("MONGO_DB")

    # Neo4j
    NEO4J_URI: str = os.getenv("NEO4J_URI")
    NEO4J_USER: str = os.getenv("NEO4J_USER")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD")

    # Redis
    REDIS_HOST: str = os.getenv("REDIS_HOST")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", 6379))
    REDIS_PASSWORD: str = os.getenv("REDIS_PASSWORD")  # optional

    # Qdrant
    QDRANT_HOST: str = os.getenv("QDRANT_HOST")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", 6333))
    QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY")

    # LLM API Keys
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY")
    
    # AWS Configuration (for Neptune)
    AWS_ACCESS_KEY_ID: str = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: str = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
    NEPTUNE_ENDPOINT: str = os.getenv("NEPTUNE_ENDPOINT")
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", 1536))
    
    # Graph Database Configuration
    GRAPH_DB_TYPE: str = os.getenv("GRAPH_DB_TYPE", "neo4j")  # Options: neo4j, neptune


# Initialize settings
settings = Settings()


# MongoDB Client
mongo_client = MongoClient(settings.MONGO_URI)
mongo_db = mongo_client[settings.MONGO_DB]

# Neo4j Driver
neo4j_driver = GraphDatabase.driver(
    settings.NEO4J_URI,
    auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
)

# Redis Client
redis_client = redis.Redis(
    host=settings.REDIS_HOST,
    port=settings.REDIS_PORT,
    password=settings.REDIS_PASSWORD,
    decode_responses=True
)

# Qdrant Client
qdrant_client = QdrantClient(
    url=f"{os.getenv('QDRANT_SCHEME', 'https')}://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}",
    api_key=settings.QDRANT_API_KEY or None
)

# Ensure Qdrant collection exists
# create once; recreate_collection here used to wipe every vector on each restart/reload
if not qdrant_client.collection_exists("entities"):
  qdrant_client.create_collection(
    collection_name="entities",
    vectors_config=models.VectorParams(
        size=384,  # depends on embedding model
        distance=models.Distance.COSINE
    )
)
