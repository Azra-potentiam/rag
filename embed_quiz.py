import os
import json
import time
from tqdm import tqdm
import ollama

# -----------------------------
# 1️⃣ Setup paths
# -----------------------------
CHUNKS_JSON = "./chunks/quiz_scitechnology_cleaned.json"
OUTPUT_DIR = "./embeddings"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EMBEDDINGS_JSON = os.path.join(OUTPUT_DIR, "quiz_scitechnology_embeddings.json")
METADATA_JSON = os.path.join(OUTPUT_DIR, "quiz_scitechnology_metadata.json")

# -----------------------------
# 2️⃣ Load chunks
# -----------------------------
with open(CHUNKS_JSON, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"📄 Total MCQs to embed: {len(chunks)}")

# -----------------------------
# 3️⃣ Generate embeddings
# -----------------------------
embeddings = []
metadata = []

RETRIES = 3

for idx, mcq in enumerate(tqdm(chunks, desc="Embedding MCQs")):
    # Combine question + options into a single string
    text_parts = [mcq["question"]] + [f"{k}: {v}" for k, v in mcq["options"].items()]
    text = " ".join(text_parts).strip()

    if not text:
        embeddings.append([])
        metadata.append({})
        continue

    attempt = 0
    while attempt < RETRIES:
        try:
            response = ollama.embeddings(model="mxbai-embed-large", prompt=text)
            emb = response.get("embedding") or response.get("embeddings")
            if emb is None:
                raise ValueError(f"No embeddings returned for MCQ {idx}")
            embeddings.append(emb)

            meta = {
                "question_number": mcq.get("question_number"),
                "question": mcq.get("question"),
                "options": mcq.get("options"),
                "correct_answer": mcq.get("correct_answer")
            }
            metadata.append(meta)
            break
        except Exception as e:
            attempt += 1
            print(f"⚠️ MCQ {idx+1} failed (attempt {attempt}): {e}")
            time.sleep(3)
    else:
        print(f"❌ Failed MCQ {idx+1} after {RETRIES} retries. Adding empty embedding.")
        embeddings.append([])
        metadata.append({})

# -----------------------------
# 4️⃣ Save embeddings and metadata
# -----------------------------
with open(EMBEDDINGS_JSON, "w", encoding="utf-8") as f:
    json.dump(embeddings, f, ensure_ascii=False, indent=2)

with open(METADATA_JSON, "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print(f"✅ Finished embedding {len(embeddings)} MCQs.")
print(f"📂 Embeddings saved to: {EMBEDDINGS_JSON}")
print(f"📂 Metadata saved to: {METADATA_JSON}")
