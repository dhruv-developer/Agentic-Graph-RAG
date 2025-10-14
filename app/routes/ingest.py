from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.full_pipeline_service import FullPipelineService

router = APIRouter()

@router.post("/full_pipeline")
async def ingest_full_pipeline(file: UploadFile = File(...)):
    """
    Endpoint to handle document ingestion:
    1. Accept PDF or text file
    2. Extract text
    3. Generate embeddings & store in Qdrant
    4. Generate ontology & store in MongoDB + Neo4j
    5. Cache raw text in Redis
    """
    try:
        file_bytes = await file.read()
        result = await FullPipelineService.process_document({
            "file_bytes": file_bytes,
            "filename": file.filename
        })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
