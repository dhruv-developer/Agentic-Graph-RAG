#!/usr/bin/env bash
# Run the API against LOCAL databases (docker compose up -d neo4j redis qdrant  + local/docker MongoDB on 27017).
# These env vars override the cloud values in .env (python-dotenv never overrides existing env vars).
cd "$(dirname "$0")"
export NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=password
export MONGO_URI=mongodb://localhost:27017 MONGO_DB=agentic_graphrag
export REDIS_HOST=localhost REDIS_PORT=6379 REDIS_PASSWORD=
export QDRANT_HOST=localhost QDRANT_PORT=6333 QDRANT_API_KEY= QDRANT_SCHEME=http
export EMBED_DEVICE=cpu   # torch MPS crashes on macOS 14.2
export GROQ_MODEL=${GROQ_MODEL:-openai/gpt-oss-120b}   # llama-3.3-70b-versatile no longer served
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}            # set 0 on first run to download the embedding model
exec venv/bin/python -m uvicorn app.main:app --reload --port 8000
