# Cost-Constrained RAG Pipeline for Art Knowledge Retrieval

## Overview

This project implements a production-minded Retrieval-Augmented Generation (RAG) pipeline built under a strict cost constraint. Rather than optimizing for model novelty, the focus is on data engineering fundamentals: batch processing, cost efficiency, reproducibility, and system observability.

The system ingests art-related documents, cleans and chunks them, generates embeddings using OpenAI’s low-cost embedding model, and serves grounded answers through a thin FastAPI layer and a CLI interface.

The project is intentionally scoped to resemble how an internal data platform team might prototype and validate an LLM-powered service.

## Architecture

The pipeline follows a Bronze → Silver → Gold data model commonly used in data engineering:

Bronze: Raw scraped or collected documents

Silver: Cleaned, normalized, and chunked text with metadata

Gold: Embedded vectors ready for retrieval

Data Flow Components:

Documents → Cleaning & Chunking → Embeddings → Vector Retrieval → Context Assembly → LLM Answer

Key architectural decisions:

-   Stateless retrieval and generation

-   Explicit boundaries between ingestion, retrieval, and serving

-   Minimal abstractions to keep behavior easy-to-use and transparent

## Why This Project

Most RAG demos ignore:

-   Cost modeling
-   Batch vs online tradeoffs
-   Incremental rebuilds

This project intentionally emphasizes those concerns.

## Tech Stack

-   Python
-   FastAPI
-   OpenAI API

## Cost Controls

-   Batched embedding requests
-   Deduplicated chunks
-   Small embedding model
-   Retrieval-first prompting

Total spend during development: <$20

## Running the System

### 1. Prepare Your Environment

Make sure you have installed all dependencies, ideally in a virtual environment:

```bash
python -m venv .env
source .env/bin/activate  # On Windows: .env\Scripts\activate
pip install -r requirements.txt
```

### 2. Add Your Data

Place your source documents in the `data/bronze/` folder.
Supported formats include `.html` and `.txt`.
Example files already included:

-   `artist_statement_jin_sun.html`
-   `moma_faqs.html`
-   `whiskers_and_raindrops_art_description.txt`

### 3. Parse and Chunk Documents

Run the parser and chunker to process your raw data:

```bash
python extractor/parse_and_chunk.py
```

-   This converts your bronze data into `data/silver/chunks.json`.

### 4. Generate Embeddings

Embed the processed chunks for retrieval:

```bash
python embed/embed_documents.py
```

-   This creates `data/gold/embeddings.json`.

### 5. Configure the LLM

Update `rag/llm.py` with your reasoning model API key.  
Make sure the `OPENAI_API_KEY` environment variable is set:

```bash
export OPENAI_API_KEY="your_openai_api_key_here"   # Windows: setx OPENAI_API_KEY "your_openai_api_key_here"
```

-   `rag/llm.py` will use this key to generate answers via your chosen model (default: `gpt-4o-mini`).

### 6. Set Model Cost Info

Update `rag/cost.py` to include the per-token prices of your model.  
Example:

```python
PRICES = {
    "gpt-4o-mini": {
        "input": 0.00015 / 1000,
        "output": 0.0006 / 1000
    }
}
```

-   This is used to estimate the cost of generating answers.

### 7. Generate an Answer

Once embeddings and configuration are ready, you can generate answers:

```bash
python -m rag.generate
```

### 8. Run Evaluation

Test your system with evaluation cases:

```bash
python -m rag.evaluate
```

### 9. CLI

Ask questions directly from the command line:

```bash
python cli.py "Are backpacks allowed at MoMA?"
```

### 10. API

Run the API server to serve your system:

```bash
uvicorn api.main:app --reload
```

-   Open the docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Example Query Flow

1. User submits a question (API or CLI)

2. Relevant chunks are retrieved from embedded data

3. Context is injected into a constrained prompt

4. The LLM generates an answer strictly from context

5. If information is missing, the system explicitly refuses

## Evaluation

-   Token usage per query
-   Latency tracking
-   Cost per query
-   Manual accuracy checks

## Future Improvements

-   Incorporate FAISS for more robust clustering
-   Document freshness scoring
-   Include citations with answers
