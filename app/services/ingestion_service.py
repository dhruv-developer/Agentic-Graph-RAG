# import io
# from uuid import uuid4
# from sentence_transformers import SentenceTransformer
# from app.config import mongo_db, qdrant_client, redis_client
# from PyPDF2 import PdfReader

# model = SentenceTransformer('all-MiniLM-L6-v2')

# class IngestionService:

#     @staticmethod
#     async def full_pipeline(data: dict):
#         file_bytes = data.get("file_bytes")
#         filename = data.get("filename")
#         if not file_bytes:
#             raise ValueError("No file uploaded")

#         # 1️⃣ Extract text (only PDF for now)
#         text = ""
#         if filename.endswith(".pdf"):
#             pdf = PdfReader(io.BytesIO(file_bytes))
#             for page in pdf.pages:
#                 text += page.extract_text() + "\n"
#         else:
#             text = file_bytes.decode("utf-8", errors="ignore")

#         if not text.strip():
#             raise ValueError("No text could be extracted from the file")

#         # 2️⃣ Store in MongoDB
#         doc_id = str(uuid4())
#         doc_record = {"_id": doc_id, "filename": filename, "content": text}
#         try:
#             mongo_db.documents.insert_one(doc_record)
#         except Exception as e:
#             raise Exception(f"MongoDB insert error: {str(e)}")

#         # 3️⃣ Convert to embeddings
#         try:
#             embedding = model.encode(text).tolist()
#         except Exception as e:
#             raise Exception(f"Embedding error: {str(e)}")

#         # 4️⃣ Store in Qdrant
#         try:
#             qdrant_client.upsert(
#                 collection_name="entities",
#                 points=[{
#                     "id": doc_id,
#                     "vector": embedding,
#                     "payload": {"content": text, "filename": filename}
#                 }]
#             )
#         except Exception as e:
#             raise Exception(f"Qdrant upsert error: {str(e)}")

#         # 5️⃣ Cache in Redis
#         try:
#             redis_client.set(f"doc:{doc_id}", text, ex=3600)
#         except:
#             pass

#         return {"doc_id": doc_id, "status": "success"}

