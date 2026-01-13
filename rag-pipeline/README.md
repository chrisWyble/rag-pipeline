# Cost-Constrained RAG Pipeline for Art Knowledge Retrieval

## Overview

This project implements a production-minded Retrieval-Augmented Generation (RAG) system
under a strict $35 budget constraint. The focus is on data engineering fundamentals:
batch processing, cost efficiency, reproducibility, and system observability.

The system ingests art-related documents, cleans and chunks them, embeds content using
OpenAI embeddings, stores vectors locally using FAISS, and serves queries via a FastAPI endpoint.

## Architecture

Bronze → Silver → Gold data layers:

-   Bronze: Raw scraped or collected documents
-   Silver: Cleaned, chunked, metadata-enriched text
-   Gold: Embedded vectors + FAISS index

Key components:

-   FAISS for local vector search (cost-free)
-   OpenAI embeddings (batched + cached)
-   FastAPI for low-latency retrieval
-   Explicit cost and latency tracking

## Why This Project

Most RAG demos ignore:

-   Cost modeling
-   Batch vs online tradeoffs
-   Storage layout
-   Incremental rebuilds

This project intentionally emphasizes those concerns.

## Tech Stack

-   Python
-   FAISS
-   FastAPI
-   OpenAI API
-   SQLite / JSON for metrics

## Cost Controls

-   Batched embedding requests
-   Deduplicated chunks
-   Small embedding model
-   Retrieval-first prompting

Total spend during development: <$20

## Example Query Flow

1. User submits question
2. Top-K semantic retrieval via FAISS
3. Context injected into constrained prompt
4. Answer returned with citations

## Evaluation

-   Token usage per query
-   Latency tracking
-   Retrieval hit inspection
-   Manual accuracy checks

## Future Improvements

-   Incremental embedding updates
-   Document freshness scoring
-   Automated retrieval evaluation
