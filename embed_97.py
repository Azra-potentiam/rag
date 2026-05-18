import os
import json
import time
from tqdm import tqdm
import ollama

# -----------------------------
# 1️⃣ Paths
# -----------------------------
CHUNKS_JSON = "./chunks/97_genr_cleaned_split.json"
OUTPUT_DIR = "./embeddings"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EMBEDDINGS_JSON = os.path.join(OUTPUT_DIR, "97_genr_mxbai_embeddings.json")
METADATA_JSON = os.path.join(OUTPUT_DIR, "97_genr_mxbai_metadata.json")

# -----------------------------
# 2️⃣ Load chunks
# -----------------------------
if not os.path.exists(CHUNKS_JSON):
    raise FileNotFoundError(f"❌ Missing input file: {CHUNKS_JSON}")

with open(CHUNKS_JSON, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"📄 Total chunks to embed: {len(chunks)}")

# -----------------------------
# 3️⃣ Generate embeddings
# -----------------------------
embeddings = []
metadata = []

RETRIES = 3

for idx, chunk in enumerate(tqdm(chunks, desc="Embedding chunks", ncols=80)):
    text = chunk.get("text", "").strip()
    if not text:
        embeddings.append([])
        metadata.append({})
        continue

    for attempt in range(RETRIES):
        try:
            # Generate embedding using Ollama
            response = ollama.embeddings(model="mxbai-embed-large", prompt=text)
            emb = response.get("embedding") or response.get("embeddings")
            if not emb:
                raise ValueError("Empty embedding response")

            embeddings.append(emb)
            metadata.append({
                "pdf_name": chunk.get("pdf_name"),
                "page": chunk.get("page"),
                "type": chunk.get("type"),
                "text": text
            })
            break
        except Exception as e:
            print(f"⚠️ Error embedding chunk {idx+1} (attempt {attempt+1}): {e}")
            time.sleep(2)
    else:
        print(f"❌ Skipped chunk {idx+1} after {RETRIES} failed attempts.")
        embeddings.append([])
        metadata.append({
            "pdf_name": chunk.get("pdf_name"),
            "page": chunk.get("page"),
            "type": chunk.get("type"),
            "text": text,
            "error": str(e)
        })

# -----------------------------
# 4️⃣ Save results
# -----------------------------
with open(EMBEDDINGS_JSON, "w", encoding="utf-8") as f:
    json.dump(embeddings, f, ensure_ascii=False, indent=2)

with open(METADATA_JSON, "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print("\n✅ Embedding complete!")
print(f"📦 {len(embeddings)} embeddings saved → {EMBEDDINGS_JSON}")
print(f"🗂️ Metadata saved → {METADATA_JSON}")
