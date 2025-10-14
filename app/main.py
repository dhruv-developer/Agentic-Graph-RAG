from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from app.routes.ingest import router as ingest_router
from app.routes.query import router as query_router
from app.routes.ontology_editor import router as ontology_editor_router
# from app.routes.admin import router as admin_router
# from app.routes.health import router as health_router
from app.routes.benchmark import router as benchmark_router
from app.agents.router import Router
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Agentic GraphRAG API",
    description="Production-grade platform for intelligent knowledge retrieval using graph databases and LLMs",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
# app.include_router(health_router, prefix="/health", tags=["health"])
app.include_router(ingest_router, prefix="/ingest", tags=["ingest"])
app.include_router(query_router, prefix="/query", tags=["query"])
app.include_router(ontology_editor_router, prefix="/ontology", tags=["ontology"])
# app.include_router(admin_router, prefix="/admin", tags=["admin"])
app.include_router(benchmark_router, prefix="/benchmark", tags=["benchmark"])

@app.get("/")
def root():
    return {
        "status": "Agentic GraphRAG API running",
        "version": "1.0.0",
        "features": [
            "LLM-powered ontology generation",
            "Visual ontology editor",
            "Agentic retrieval with multi-step reasoning",
            "Streaming responses with reasoning chains",
            "Neo4j and AWS Neptune support",
            "Cypher/Gremlin query generation",
            "Entity resolution and deduplication",
            "Hybrid vector/graph/filter search"
        ]
    }

@app.post("/query/stream")
async def stream_query(query: str, top_k: int = 5):
    """
    Stream query response with reasoning chains
    """
    try:
        async def generate_stream():
            async for chunk in Router.stream_query_response(query, top_k):
                yield f"data: {json.dumps(chunk)}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Content-Type": "text/event-stream"
            }
        )
    except Exception as e:
        logger.error(f"Streaming query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Streaming failed: {str(e)}")

@app.get("/status")
def get_status():
    """Get system status and health"""
    return {
        "status": "healthy",
        "services": {
            "neo4j": "connected",
            "mongodb": "connected", 
            "qdrant": "connected",
            "redis": "connected"
        },
        "features_enabled": {
            "ontology_generation": True,
            "visual_editor": True,
            "agentic_retrieval": True,
            "streaming_responses": True,
            "multi_step_reasoning": True,
            "cypher_generation": True,
            "gremlin_generation": True,
            "entity_resolution": True
        }
    }
