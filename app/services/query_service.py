import json
from sentence_transformers import SentenceTransformer
from app.config import mongo_db, qdrant_client, redis_client, neo4j_driver

model = SentenceTransformer('all-MiniLM-L6-v2', device=__import__('os').getenv('EMBED_DEVICE') or None)

class QueryService:

    @staticmethod
    async def run_query(query_text: str, top_k: int = 5):
        results = []

        # 1️⃣ Check Redis cache
        try:
            cached = redis_client.get(f"query:{query_text}")
            if cached:
                return json.loads(cached)
        except:
            pass

        # 2️⃣ MongoDB search
        try:
            collection = mongo_db.documents
            mongo_results = []
            if "documents" in mongo_db.list_collection_names():
                indexes = collection.index_information()
                if any("text" in idx for idx in indexes):
                    mongo_results = list(collection.find(
                        {"$text": {"$search": query_text}},
                        {"score": {"$meta": "textScore"}, "content": 1}
                    ).sort([("score", {"$meta": "textScore"})]).limit(top_k))
                else:
                    mongo_results = list(collection.find(
                        {"content": {"$regex": query_text, "$options": "i"}},
                        {"content": 1}
                    ).limit(top_k))
            results.extend([{"source": "mongo", "data": r} for r in mongo_results])
        except:
            pass

        # 3️⃣ Qdrant similarity search
        try:
            query_embedding = model.encode(query_text).tolist()
            qdrant_results = qdrant_client.search(
                collection_name="entities",
                query_vector=query_embedding,
                limit=top_k
            )
            results.extend([{"source": "qdrant", "data": r.payload} for r in qdrant_results])
        except:
            pass

        # 4️⃣ Neo4j graph search
        try:
            with neo4j_driver.session() as session:
                query = """
                MATCH (n)-[r]->(m)
                WHERE toLower(n.name) CONTAINS toLower($text)
                   OR toLower(m.name) CONTAINS toLower($text)
                RETURN n.name AS from_node, type(r) AS relation, m.name AS to_node
                LIMIT $top_k
                """
                neo4j_results = session.run(query, text=query_text, top_k=top_k)
                results.extend([{"source": "neo4j", "data": dict(r)} for r in neo4j_results])
        except:
            pass

        # 5️⃣ Cache results in Redis
        try:
            redis_client.set(f"query:{query_text}", json.dumps(results), ex=1800)
        except:
            pass

        return results
