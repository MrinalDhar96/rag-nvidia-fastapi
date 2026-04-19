from fastapi import FastAPI
import requests
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv()
API_KEY = os.getenv("NVIDIA_API_KEY")

MODEL = "meta/llama-3.1-8b-instruct"

# =========================
# VALIDATE API KEY
# =========================
if not API_KEY:
    raise ValueError("❌ NVIDIA_API_KEY not found. Check your .env file")

print("✅ API KEY LOADED:", API_KEY[:10])

# =========================
# LOAD DOCUMENTS
# =========================
def load_docs():
    with open("data.txt", "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

docs = load_docs()

# =========================
# EMBEDDING MODEL
# =========================
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embed_model.encode(docs)

# =========================
# VECTOR STORE (FAISS)
# =========================
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))

# =========================
# RETRIEVAL
# =========================
def retrieve(query, k=2):
    q_emb = embed_model.encode([query])
    D, I = index.search(np.array(q_emb), k)
    return [docs[i] for i in I[0]]

# =========================
# LLM CALL (ROBUST)
# =========================
def generate_answer(query):
    context = "\n".join(retrieve(query))

    # limit context size (important)
    context = context[:1000]

    prompt = f"""
You are a helpful AI assistant.
Answer ONLY using the context below.

Context:
{context}

Question:
{query}
"""

    try:
        res = requests.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY.strip()}",
                "Content-Type": "application/json"
            },
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 200
            },
            timeout=30
        )

        print("STATUS:", res.status_code)
        print("RAW:", res.text)

        data = res.json()

        if "choices" in data:
            return data["choices"][0]["message"]["content"]
        else:
            return f"API Error: {data}"

    except Exception as e:
        return f"Exception: {str(e)}"

# =========================
# FASTAPI APP
# =========================
app = FastAPI()

@app.get("/")
def home():
    return {"message": "RAG API running 🚀"}

@app.get("/test")
def test():
    return {"api_key_loaded": API_KEY[:10]}

@app.get("/rag")
def rag(q: str):
    answer = generate_answer(q)
    return {
        "question": q,
        "answer": answer
    }