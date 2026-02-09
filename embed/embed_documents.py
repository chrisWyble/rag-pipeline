import os
import json
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

# ---------- Config ----------
DATA_DIR = Path("data/silver")
OUTPUT_DIR = Path("data/gold")
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
MODEL = "text-embedding-3-small"  # cheapest
# ----------------------------

load_dotenv(dotenv_path=".env")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY not set. Check your .env file.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_documents() -> List[dict]:
    chunks_file = DATA_DIR / "chunks.json"

    if not chunks_file.exists():
        raise FileNotFoundError("chunks.json not found in data/silver")

    with chunks_file.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    return chunks



def chunk_text(text: str) -> List[str]:
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunk = " ".join(words[start:end]).strip()

        if len(chunk) > 50:  # skip garbage
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks



def embed_texts(texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(
        model=MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]


def main():
    all_records = []

    documents = load_documents()
    print(f"Loaded {len(documents)} chunks from silver data")

    for doc in documents:
        chunks = chunk_text(doc["text"])
        print(f"{doc['source_file']} → {len(chunks)} chunks")

        embeddings = embed_texts(chunks)

        for chunk, embedding in zip(chunks, embeddings):
            all_records.append({
                "source": doc["source_file"],
                "text": chunk,
                "embedding": embedding
            })

    output_file = OUTPUT_DIR / "embeddings.json"
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2)

    print(f"Saved {len(all_records)} embeddings to {output_file}")


if __name__ == "__main__":
    
    OUTPUT_FILE = OUTPUT_DIR / "embeddings.json"

    if OUTPUT_FILE.exists():
        raise RuntimeError(
            f"{OUTPUT_FILE} already exists. "
            "Delete it if you want to re-embed."
        )

    
    main()
