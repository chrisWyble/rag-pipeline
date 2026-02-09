import json
from pathlib import Path
from bs4 import BeautifulSoup

BRONZE_DIR = Path("data/bronze")
OUTPUT_PATH = Path("data/silver/chunks.json")

CHUNK_SIZE = 400  # words, not tokens (good enough + cheap)

def load_document(path: Path) -> str:
    if path.suffix == ".html":
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator=" ")
    else:
        return path.read_text(encoding="utf-8")

def normalize(text: str) -> str:
    noise_phrases = [
        "We use our own and third-party cookies",
        "This site uses technology that is not supported by your browser",
        "Skip to main content"
    ]
    for phrase in noise_phrases:
        text = text.replace(phrase, "")
    return " ".join(text.split())


def chunk_text(text: str, chunk_size: int):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])

def main():
    chunks = []

    for path in BRONZE_DIR.iterdir():
        if path.name == "manifest.json":
            continue

        raw_text = load_document(path)
        clean_text = normalize(raw_text)

        for idx, chunk in enumerate(chunk_text(clean_text, CHUNK_SIZE)):
            chunks.append({
                "text": chunk,
                "source_file": path.name,
                "title": path.stem,
                "chunk_id": idx
            })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"Wrote {len(chunks)} chunks")

if __name__ == "__main__":
    main()
