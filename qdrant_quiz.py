import os
import json
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# -----------------------------
# 1️⃣ Configuration
# -----------------------------
EMBEDDINGS_JSON = "./embeddings/quiz_scitechnology_embeddings.json"
METADATA_JSON = "./embeddings/quiz_scitechnology_metadata.json"
COLLECTION_NAME = "quiz_scitechnology_collection"

VECTOR_SIZE = 1024  # Match mxbai-embed-large
BATCH_SIZE = 50     # Adjust batch size if needed

QDRANT_URL = "https://b07b612e-b4da-4f7e-96b7-f5f5edb9a1d8.europe-west3-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.mzBg_tUtoRHL9-lUFsyEhMVLTceil33MRMXO6ftnFaI"

# -----------------------------
# 2️⃣ Initialize Qdrant client
# -----------------------------
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=300)

# -----------------------------
# 3️⃣ Create collection if not exists
# -----------------------------
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )
    print(f"✅ Created collection '{COLLECTION_NAME}'")
else:
    print(f"ℹ️ Collection '{COLLECTION_NAME}' already exists")

# -----------------------------
# 4️⃣ Load embeddings and metadata
# -----------------------------
with open(EMBEDDINGS_JSON, "r", encoding="utf-8") as f:
    embeddings = json.load(f)

with open(METADATA_JSON, "r", encoding="utf-8") as f:
    metadata = json.load(f)

# -----------------------------
# 5️⃣ Prepare points for upload
# -----------------------------
points = [
    PointStruct(id=i, vector=embeddings[i], payload=metadata[i])
    for i in range(len(embeddings))
    if embeddings[i] and len(embeddings[i]) == VECTOR_SIZE
]

print(f"📌 Prepared {len(points)} points for upload")

# -----------------------------
# 6️⃣ Upload in batches
# -----------------------------
for i in range(0, len(points), BATCH_SIZE):
    batch = points[i:i+BATCH_SIZE]
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=batch,
        wait=True
    )
    print(f"📤 Uploaded batch {i//BATCH_SIZE + 1} ({len(batch)} points)")

print(f"\n✅ Upload complete. Total points uploaded: {len(points)}")
