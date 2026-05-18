import ollama
from qdrant_client import QdrantClient

# -----------------------------
# Configuration
# -----------------------------
QDRANT_URL = "https://b07b612e-b4da-4f7e-96b7-f5f5edb9a1d8.europe-west3-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.mzBg_tUtoRHL9-lUFsyEhMVLTceil33MRMXO6ftnFaI"
COLLECTION_NAME = "quiz_scitechnology_collection"
EMBED_MODEL = "mxbai-embed-large:latest"  # Your embedding model
LLAMA_MODEL = "llama3.2:latest"
TOP_K = 3

# -----------------------------
# Initialize Qdrant client
# -----------------------------
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=300)
if client.collection_exists(COLLECTION_NAME):
    print(f"✅ Connected to Qdrant collection: {COLLECTION_NAME}")
else:
    raise ValueError(f"Collection '{COLLECTION_NAME}' does not exist!")

# -----------------------------
# Functions
# -----------------------------
def get_query_embedding(query):
    response = ollama.embeddings(model=EMBED_MODEL, prompt=query)
    emb = response.get("embedding") or response.get("embeddings")
    if emb and isinstance(emb[0], list):
        emb = emb[0]  # flatten if nested
    return emb or []

def retrieve_context(query_embedding, k=TOP_K):
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=k,
        with_payload=True
    )
    return [point.payload for point in results.points]

def format_question_with_answer(chunk):
    question_text = chunk.get("question", "")
    options = chunk.get("options", {})
    correct_letter = chunk.get("correct_answer", "").upper()
    correct_text = options.get(correct_letter.lower(), "N/A")

    options_str = "\n".join([f"{k}. {v}" for k, v in options.items()])
    formatted = (
        f"❓ Question:\n{question_text}\n\n"
        f"Options:\n{options_str}\n\n"
        f"✅ Correct Answer: {correct_text}"
    )
    return formatted

def answer_question():
    print("🤖 Ready to answer MCQ questions! Type 'exit' to quit.\n")
    while True:
        question = input("❓ Enter your question: ").strip()
        if question.lower() == "exit":
            break

        query_emb = get_query_embedding(question)
        if not query_emb:
            print("⚠️ Could not generate embedding for your question.")
            continue

        chunks = retrieve_context(query_emb)
        if not chunks:
            print("❌ Could not match question to any stored chunk.")
            continue

        # Use the top chunk
        top_chunk = chunks[0]
        formatted_output = format_question_with_answer(top_chunk)
        print("\n" + formatted_output + "\n")

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    answer_question()

