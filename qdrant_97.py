import os
import json
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# -----------------------------
# 1️⃣ Configuration
# -----------------------------
EMBEDDINGS_JSON = "./embeddings/97_genr_mxbai_embeddings.json"
METADATA_JSON = "./embeddings/97_genr_mxbai_metadata.json"
COLLECTION_NAME = "97_genr_collection"
VECTOR_SIZE = 1024  # For mxbai-embed-large
BATCH_SIZE = 100

QDRANT_URL = "https://b07b612e-b4da-4f7e-96b7-f5f5edb9a1d8.europe-west3-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.mzBg_tUtoRHL9-lUFsyEhMVLTceil33MRMXO6ftnFaI"

# -----------------------------
# 2️⃣ Initialize client
# -----------------------------
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=300)

# -----------------------------
# 3️⃣ Create collection (if missing)
# -----------------------------
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )
    print(f"✅ Created new collection: {COLLECTION_NAME}")
else:
    print(f"ℹ️ Collection '{COLLECTION_NAME}' already exists")

# -----------------------------
# 4️⃣ Load embeddings + metadata
# -----------------------------
if not os.path.exists(EMBEDDINGS_JSON) or not os.path.exists(METADATA_JSON):
    raise FileNotFoundError("❌ Missing embeddings or metadata JSON files.")

with open(EMBEDDINGS_JSON, "r", encoding="utf-8") as f:
    embeddings = json.load(f)

with open(METADATA_JSON, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"📄 Loaded {len(embeddings)} embeddings")

# -----------------------------
# 5️⃣ Prepare Qdrant points
# -----------------------------
valid_points = []
for i, emb in enumerate(embeddings):
    # Skip invalid embeddings
    if not emb or len(emb) != VECTOR_SIZE:
        continue

    meta = metadata[i]
    payload = {
        "pdf_name": meta.get("pdf_name"),
        "page": meta.get("page"),
        "type": meta.get("type"),
        "text": meta.get("text"),
    }

    valid_points.append(
        PointStruct(id=i, vector=emb, payload=payload)
    )

print(f"📏 Prepared {len(valid_points)} valid embeddings for upload")

# -----------------------------
# 6️⃣ Upload in batches
# -----------------------------
for i in range(0, len(valid_points), BATCH_SIZE):
    batch = valid_points[i:i+BATCH_SIZE]
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=batch,
        wait=True
    )
    print(f"📤 Uploaded batch {i//BATCH_SIZE + 1} ({len(batch)} points)")

print(f"\n✅ Upload complete. Total uploaded: {len(valid_points)} → '{COLLECTION_NAME}'")
