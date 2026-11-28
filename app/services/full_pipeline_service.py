import io
from uuid import uuid4
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from app.config import mongo_db, qdrant_client, redis_client, neo4j_driver, settings
from app.services.entity_resolution import resolve_and_merge_entities
from app.services.ontology_service import OntologyService
import logging

logger = logging.getLogger("full_pipeline")
logger.setLevel(logging.INFO)

model = SentenceTransformer("all-MiniLM-L6-v2", device=__import__('os').getenv('EMBED_DEVICE') or None)

class FullPipelineService:

    @staticmethod
    async def process_document(data: dict):
        """
        Complete pipeline:
        1️⃣ Extract text (PDF / raw text)
        2️⃣ Store in MongoDB
        3️⃣ Generate embeddings → store in Qdrant
        4️⃣ Generate ontology → store in MongoDB + Neo4j
        5️⃣ Entity resolution & deduplication
        6️⃣ Cache in Redis
        """
        file_bytes = data.get("file_bytes")
        filename = data.get("filename")
        if not file_bytes:
            raise ValueError("No file uploaded")

        # -----------------------------
        # 1️⃣ Extract text
        # -----------------------------
        text = ""
        if filename.endswith(".pdf"):
            pdf = PdfReader(io.BytesIO(file_bytes))
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        else:
            text = file_bytes.decode("utf-8", errors="ignore")

        if not text.strip():
            raise ValueError("No text could be extracted from the file")

        # -----------------------------
        # 2️⃣ Store in MongoDB
        # -----------------------------
        doc_id = str(uuid4())
        doc_record = {"_id": doc_id, "filename": filename, "content": text}
        try:
            mongo_db.documents.insert_one(doc_record)
        except Exception as e:
            raise Exception(f"MongoDB insert error: {str(e)}")

        # -----------------------------
        # 3️⃣ Generate embeddings → Qdrant
        # -----------------------------
        try:
            embedding = model.encode(text).tolist()  # 384-dim
            qdrant_client.upsert(
                collection_name="entities",
                points=[{
                    "id": doc_id,
                    "vector": embedding,
                    "payload": {"content": text, "filename": filename}
                }]
            )
        except Exception as e:
            raise Exception(f"Qdrant upsert error: {str(e)}")

        # -----------------------------
        # 4️⃣ Generate ontology → MongoDB + Neo4j
        # -----------------------------
        try:
            ontology_result = await OntologyService.generate_ontology(doc_id, text)
        except Exception as e:
            raise Exception(f"Ontology generation error: {str(e)}")

        # -----------------------------
        # 5️⃣ Entity resolution & deduplication
        # -----------------------------
        try:
            # Extract entity mentions from ontology
            entity_mentions = ontology_result.get("entities", [])  # list of strings
            resolved_entities = resolve_and_merge_entities(entity_mentions, doc_id=doc_id)
        except Exception as e:
            logger.warning(f"Entity resolution failed: {str(e)}")
            resolved_entities = []

        # -----------------------------
        # 5️⃣b Write ontology relationships to Neo4j (edges between :Entity nodes)
        # -----------------------------
        try:
            rels = (ontology_result.get("ontology") or {}).get("relationships", []) or []
            with neo4j_driver.session() as session:
                for rel in rels:
                    src, tgt = rel.get("source"), rel.get("target")
                    rtype = rel.get("relation") or rel.get("type") or "RELATED_TO"
                    if not src or not tgt:
                        continue
                    session.run(
                        """
                        MERGE (a:Entity {name: $src})
                        MERGE (b:Entity {name: $tgt})
                        MERGE (a)-[r:RELATION {type: $rtype}]->(b)
                        SET r.confidence = $conf, r.doc_id = $doc_id
                        """,
                        src=src, tgt=tgt, rtype=str(rtype),
                        conf=rel.get("confidence"), doc_id=doc_id,
                    )
        except Exception as e:
            logger.warning(f"Relationship write failed: {str(e)}")

        # -----------------------------
        # 6️⃣ Cache in Redis
        # -----------------------------
        try:
            redis_client.set(f"doc:{doc_id}", text, ex=3600)
        except Exception as e:
            logger.warning(f"Redis caching failed: {str(e)}")

        return {
            "doc_id": doc_id,
            "filename": filename,
            "status": "success",
            "ontology_id": ontology_result.get("ontology_id"),
            "ontology_summary": ontology_result.get("ontology"),
            "resolved_entities": resolved_entities
        }
