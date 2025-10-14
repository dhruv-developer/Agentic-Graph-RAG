from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel
from typing import List, Dict, Any
import time
import asyncio
import logging

from app.agents.router import (
    ParserAgent,
    Router,
    VectorAgent,
    GraphAgent,
    FilterAgent,
)
from app.services.entity_resolution import (
    resolve_and_merge_entities,
    resolve_and_merge_entities_enhanced,
)

router = APIRouter()
logger = logging.getLogger("benchmark_route")

class BenchmarkRequest(BaseModel):
    question: str

@router.post("/entity_resolution")
async def benchmark_entity_resolution(request: BenchmarkRequest):
    """
    Benchmarks the legacy vs. enhanced entity resolution algorithms mathematically.
    Extracts entities from a user question and compares the time taken and
    the results produced by each version for those entities.
    """
    if not request.question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # --- Step 1: Extract entities from the question using ParserAgent ---
    analysis = await ParserAgent.analyze_query(request.question)
    mentions = [entity["name"] for entity in analysis.get("entities", [])]

    if not mentions:
        return {
            "message": "No entities were extracted from the provided question.",
            "question": request.question,
            "analysis": analysis,
        }

    results = {}

    # --- Benchmark Legacy Algorithm ("Them") ---
    try:
        start_time_legacy = time.perf_counter()
        # The legacy function is synchronous, so we run it in a thread pool to avoid blocking
        loop = asyncio.get_running_loop()
        legacy_results = await loop.run_in_executor( # Use a static doc_id for benchmarking
            None, resolve_and_merge_entities, mentions, "benchmark_doc"
        )
        end_time_legacy = time.perf_counter()
        results["legacy_algorithm"] = {
            "time_taken_seconds": float(f"{(end_time_legacy - start_time_legacy):.4f}"),
            "time_taken_milliseconds": float(f"{(end_time_legacy - start_time_legacy) * 1000:.2f}"),
            "resolved_count": len(legacy_results),
            "results": legacy_results,
        }
    except Exception as e:
        logger.error(f"Legacy benchmark failed: {e}", exc_info=True)
        results["legacy_algorithm"] = {"error": str(e)}

    # --- Benchmark Enhanced Algorithm ("Us") ---
    try:
        start_time_enhanced = time.perf_counter()
        # The enhanced function is async
        enhanced_mentions = [{"text": m, "type": "Unknown"} for m in mentions]
        enhanced_results = await resolve_and_merge_entities_enhanced(
            enhanced_mentions, "benchmark_doc"
        )
        end_time_enhanced = time.perf_counter()
        results["enhanced_algorithm"] = {
            "time_taken_seconds": float(f"{(end_time_enhanced - start_time_enhanced):.4f}"),
            "time_taken_milliseconds": float(f"{(end_time_enhanced - start_time_enhanced) * 1000:.2f}"),
            "resolved_count": len(enhanced_results),
            "results": enhanced_results,
        }
    except Exception as e:
        logger.error(f"Enhanced benchmark failed: {e}", exc_info=True)
        results["enhanced_algorithm"] = {"error": str(e)}

    return results


class QueryBenchmarkRequest(BaseModel):
    question: str
    top_k: int = 5


@router.post("/query_performance")
async def benchmark_query_performance(request: QueryBenchmarkRequest):
    """
    Benchmarks the full hybrid agentic model ("Us") against singular,
    non-hybrid methods ("Them") to provide a mathematical performance comparison.
    """
    results = {}

    # --- Benchmark 1: Full Hybrid Agentic Model ("Our Model") ---
    start_time_hybrid = time.perf_counter()
    hybrid_result = await Router.route_query_async(request.question, top_k=request.top_k)
    end_time_hybrid = time.perf_counter()
    results["hybrid_agentic_model"] = {
        "time_taken_seconds": float(f"{(end_time_hybrid - start_time_hybrid):.4f}"),
        "time_taken_milliseconds": float(f"{(end_time_hybrid - start_time_hybrid) * 1000:.2f}"),
        "total_results": hybrid_result.get("total_results", 0),
        "results": hybrid_result,
    }

    # --- Benchmark 2: Singular Non-Hybrid Methods ("Singular Methods") ---
    singular_methods = {}
    analysis = hybrid_result.get("analysis", {})
    entities = analysis.get("entities", [])
    filters = analysis.get("filters", {})

    # a) Vector Search
    start_time_vector = time.perf_counter()
    vector_results = VectorAgent.search(request.question, top_k=request.top_k)
    end_time_vector = time.perf_counter()
    singular_methods["vector_search"] = {
        "time_taken_seconds": float(f"{(end_time_vector - start_time_vector):.4f}"),
        "time_taken_milliseconds": float(f"{(end_time_vector - start_time_vector) * 1000:.2f}"),
        "results_count": len(vector_results),
    }

    # b) Graph Search
    if entities:
        start_time_graph = time.perf_counter()
        graph_search_results = []
        for entity in entities:
            graph_search_results.extend(
                GraphAgent.search_entities(entity.get("name", ""), top_k=request.top_k)
            )
        end_time_graph = time.perf_counter()
        singular_methods["graph_search"] = {
            "time_taken_seconds": float(f"{(end_time_graph - start_time_graph):.4f}"),
            "time_taken_milliseconds": float(f"{(end_time_graph - start_time_graph) * 1000:.2f}"),
            "results_count": len(graph_search_results),
        }

    # c) Filter Search
    if filters:
        start_time_filter = time.perf_counter()
        filter_results = FilterAgent.apply_filters(filters, top_k=request.top_k)
        end_time_filter = time.perf_counter()
        singular_methods["filter_search"] = {
            "time_taken_seconds": float(f"{(end_time_filter - start_time_filter):.4f}"),
            "time_taken_milliseconds": float(f"{(end_time_filter - start_time_filter) * 1000:.2f}"),
            "results_count": len(filter_results),
        }

    results["singular_methods"] = singular_methods

    return results