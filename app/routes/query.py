from fastapi import APIRouter, HTTPException, Query
from app.agents.router import Router

router = APIRouter()

# ==============================
# AGENTIC HYBRID GRAPH-RAG QUERY
# ==============================
@router.post("/")
async def query_documents(
    query: str = Query(..., description="User query to the hybrid GraphRAG system"),
    top_k: int = Query(5, description="Number of results to return per source")
):
    """
    Processes a natural language query using the full agentic routing system.
    This involves query analysis, dynamic planning, and execution of a hybrid retrieval strategy.
    """
    try:
        # Use the advanced agentic router for all queries
        result = await Router.route_query_async(query, top_k=top_k)
        if result.get("status") == "failed":
            raise HTTPException(status_code=500, detail=result.get("error", "Agentic routing failed"))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")
