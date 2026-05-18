import os
import re
import json
import hashlib
import ollama
from qdrant_client import QdrantClient

# ---------------------------------
# ⚙️ Configuration
# ---------------------------------
QDRANT_URL = "https://b07b612e-b4da-4f7e-96b7-f5f5edb9a1d8.europe-west3-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.mzBg_tUtoRHL9-lUFsyEhMVLTceil33MRMXO6ftnFaI"
COLLECTION_NAME = "97_genr_collection"

EMBED_MODEL = "mxbai-embed-large:latest"
LLAMA_MODEL = "llama3.2:latest"
TOP_K = 5
CACHE_FILE = "./rag_cache.json"

# ---------------------------------
# 🔗 Connect to Qdrant
# ---------------------------------
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=300)
if not client.collection_exists(COLLECTION_NAME):
    raise ValueError(f"❌ Collection '{COLLECTION_NAME}' does not exist!")
print(f"✅ Connected to Qdrant collection: {COLLECTION_NAME}")

# ---------------------------------
# 💾 Cache Setup
# ---------------------------------
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache = json.load(f)
else:
    cache = {}

def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

# ---------------------------------
# 🧩 Helper Functions
# ---------------------------------
def get_query_embedding(query):
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=query)
    emb = resp.get("embedding") or resp.get("embeddings")
    if emb and isinstance(emb[0], list):
        emb = emb[0]
    return emb

def retrieve_chunks(query_emb, k=TOP_K):
    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_emb,
        limit=k,
        with_payload=True
    )
    return [p.payload.get("text", "") for p in res.points if p.payload.get("text")]

def clean_answer(ans):
    ans = re.sub(r"^ANSWER[:\-–]?\s*", "", ans.strip(), flags=re.IGNORECASE)
    ans = re.sub(r"\s+", " ", ans)
    return ans.strip()

def extract_question_and_answer(text):
    text = re.sub(r"GENR-\d+;?\s*(Short Answer|Multiple Choice)?:?\s*", "", text, flags=re.IGNORECASE).strip()
    match = re.search(r"ANSWER\s*[:\-–]\s*(.+)", text, flags=re.IGNORECASE)
    if match:
        answer = clean_answer(match.group(1))
        question = text[:match.start()].strip()
        return question, answer
    return text, None

def classify_question_type(text):
    if re.search(r"\b(a\)|b\)|c\)|d\)|w\)|x\)|y\)|z\))", text, re.IGNORECASE):
        return "Multiple Choice"
    return "Short Answer"

# ---------------------------------
# 💬 Terminal Streaming (ChatGPT-style)
# ---------------------------------
def stream_llama_answer(context, question):
    prompt = f"""
You are a helpful quiz assistant.
Use ONLY the provided context. Never make up answers.

Context:
{context}

Question:
{question}

If the context includes "ANSWER:", use that directly.
If it's multiple choice, show each option on a new line and clearly mark the correct one.
If it's a short answer, provide the direct factual answer.

Respond in this format:

❓ Question: <question>

Type: <Short Answer / Multiple Choice>

✅ Correct Answer: <answer>
"""
    print("\n💬 Generating answer...\n")
    stream = ollama.chat(
        model=LLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )

    full_output = ""
    for chunk in stream:
        if "message" in chunk and "content" in chunk["message"]:
            token = chunk["message"]["content"]
            print(token, end="", flush=True)
            full_output += token
    print("\n" + "=" * 60 + "\n")
    return full_output.strip()

# ---------------------------------
# 🧠 RAG Answer Function
# ---------------------------------
def answer_question(question):
    qhash = hashlib.md5(question.lower().encode()).hexdigest()
    if qhash in cache:
        print(cache[qhash])
        return

    emb = get_query_embedding(question)
    chunks = retrieve_chunks(emb)
    if not chunks:
        print("❌ No relevant chunks found.")
        return

    # Try extracting direct answers first
    for chunk in chunks:
        q_text, ans = extract_question_and_answer(chunk)
        if ans:
            qtype = classify_question_type(chunk)

            # For MCQs, format options line by line
            if qtype == "Multiple Choice":
                options = re.findall(r"[a-dw-z]\).*?(?=\s+[a-dw-z]\)|$)", q_text, re.IGNORECASE)
                formatted_options = "\n".join(f"• {opt.strip()}" for opt in options)
                q_text = re.sub(r"[a-dw-z]\).*?(?=\s+[a-dw-z]\)|$)", "", q_text).strip()
                formatted = (
                    f"\n❓ Question: {q_text}\n\n"
                    f"Type: {qtype}\n\n"
                    f"{formatted_options}\n\n"
                    f"✅ Correct Answer: {ans}\n"
                    + "=" * 60 + "\n"
                )
            else:
                formatted = (
                    f"\n❓ Question: {q_text}\n\n"
                    f"Type: {qtype}\n\n"
                    f"✅ Correct Answer: {ans}\n"
                    + "=" * 60 + "\n"
                )

            print(formatted)
            cache[qhash] = formatted
            save_cache()
            return

    # Otherwise, stream the model output
    context_text = "\n\n".join(chunks)
    answer = stream_llama_answer(context_text, question)
    cache[qhash] = answer
    save_cache()

# ---------------------------------
# 🔁 Main Loop
# ---------------------------------
def answer_loop():
    print("\n🤖 Ready to answer questions! Type 'exit' to quit.\n")
    while True:
        question = input("❓ Enter your question: ").strip()
        if question.lower() in ["exit", "quit"]:
            print("\n👋 Goodbye!\n")
            break
        if not question:
            continue
        print("\n🧠 Searching and answering...\n")
        answer_question(question)

# ---------------------------------
# 🚀 Run Script
# ---------------------------------
if __name__ == "__main__":
    answer_loop()
