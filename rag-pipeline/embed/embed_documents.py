import os
import json
import hashlib
import faiss
import numpy as np
from openai import OpenAI

# --------------------
# Config
# --------------------
EMBED_MODEL = "text-embedding-3-small"
BATCH_SIZE = 32

INPUT_PATH = "data/silver/chunks.json"
INDEX_PATH = "index/faiss.index"
META_PATH = "index/metadata.json"

client = OpenAI()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY not set. Check your .env file.")


# --------------------
# Helpers
# --------------------
def hash_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def load_chunks():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def embed_batch(texts):
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [e.embedding for e in resp.data]

# --------------------
# Main
# --------------------
def main():
    chunks = load_chunks()
    seen = set()

    vectors = []
    metadata = []

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]

        texts = []
        metas = []

        for c in batch:
            h = hash_text(c["text"])
            if h in seen:
                continue
            seen.add(h)

            texts.append(c["text"])
            metas.append({
                "source_file": c["source_file"],
                "title": c["title"],
                "chunk_id": c["chunk_id"],
                "text_hash": h
            })

        if not texts:
            continue

        embeddings = embed_batch(texts)

        vectors.extend(embeddings)
        metadata.extend(metas)

    # Build FAISS index
    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors).astype("float32"))

    os.makedirs("index", exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Embedded and indexed {len(vectors)} chunks")

if __name__ == "__main__":
    main()
