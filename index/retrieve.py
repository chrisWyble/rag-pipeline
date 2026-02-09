import os
import json
import numpy as np
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

# ---------- Config ----------
EMBEDDINGS_FILE = Path("data/gold/embeddings.json")
MODEL = "text-embedding-3-small"
TOP_K = 4
# ---------------------------

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def load_embeddings():
    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError("Embeddings file not found. Run embedding phase first.")

    with EMBEDDINGS_FILE.open("r", encoding="utf-8") as f:
        records = json.load(f)

    texts = [r["text"] for r in records]
    sources = [r["source"] for r in records]
    embeddings = np.array([r["embedding"] for r in records])

    return texts, sources, embeddings


def embed_query(query: str) -> np.ndarray:
    response = client.embeddings.create(
        model=MODEL,
        input=query
    )
    return np.array(response.data[0].embedding)


def cosine_similarity(query_vec, doc_vecs):
    query_norm = np.linalg.norm(query_vec)
    doc_norms = np.linalg.norm(doc_vecs, axis=1)

    return np.dot(doc_vecs, query_vec) / (doc_norms * query_norm)


def retrieve(query: str, top_k: int = TOP_K):
    texts, sources, embeddings = load_embeddings()
    query_embedding = embed_query(query)

    scores = cosine_similarity(query_embedding, embeddings)
    top_indices = scores.argsort()[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "score": float(scores[idx]),
            "source": sources[idx],
            "text": texts[idx]
        })

    return results


if __name__ == "__main__":
    query = "What are MoMA's most common questions?"
    results = retrieve(query)

    print("\nTop results:\n")
    for r in results:
        print(f"Score: {r['score']:.4f}")
        print(f"Source: {r['source']}")
        print(f"Text: {r['text'][:200]}...\n")
