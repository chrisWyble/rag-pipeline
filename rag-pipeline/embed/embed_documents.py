import os
import json
import hashlib
import faiss
import numpy as np
from openai import OpenAI

client = OpenAI()
EMBED_MODEL = "text-embedding-3-small"
BATCH_SIZE = 64

INPUT_PATH = "data/silver/chunks.json"
INDEX_PATH = "index/faiss.index"
META_PATH = "index/metadata.json"

def hash_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def load_chunks():
    with open(INPUT_PATH, "r") as f:
        return json.load(f)

def embed_texts(texts):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [e.embedding for e in response.data]

def main():
    chunks = load_chunks()
    seen = set()
    vectors = []
    metadata = []

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i+BATCH_SIZE]
        texts, metas = [], []

        for c in batch:
            h = hash_text(c["text"])
            if h in seen:
                continue
            seen.add(h)
            texts.append(c["text"])
            metas.append(c)

        if not texts:
            continue

        embeddings = embed_texts(texts)
        vectors.extend(embeddings)
        metadata.extend(metas)

    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors).astype("float32"))

    os.makedirs("index", exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    with open(META_PATH, "w") as f:
        json.dump(metadata, f)

    print(f"Indexed {len(vectors)} chunks")

if __name__ == "__main__":
    main()
