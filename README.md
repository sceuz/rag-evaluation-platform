# RAG Evaluation Platform

Retrieval-augmented generation service with document ingestion, deterministic vector retrieval, source citations and offline quality checks.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![CI](https://img.shields.io/badge/tests-offline-2E8B57)

## Architecture

```mermaid
flowchart LR
    A[Documents] --> B[Chunking with overlap]
    B --> C[Deterministic embeddings]
    C --> D[Vector store]
    Q[Query] --> D
    D --> E[Top-k contexts]
    E --> F[Generator]
    F --> G[Answer + citations]
    G --> H[Evaluation]
```

## Capabilities

- document ingestion and overlapping word chunks
- deterministic feature-hashing embeddings for reproducible offline runs
- cosine vector search with stable ranking
- extractive generator with a provider interface for an external LLM
- citations containing source, chunk ID, score and excerpt
- heuristic keyword coverage, citation coverage and context precision
- FastAPI endpoints, CLI, Docker and offline unit tests

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn rag_platform.api:app --reload
```

Windows PowerShell activation

```powershell
.venv\Scripts\Activate.ps1
```

OpenAPI is available at `http://127.0.0.1:8000/docs`.

## API example

```bash
curl -X POST http://127.0.0.1:8000/v1/documents \
  -H "Content-Type: application/json" \
  -d '{"documents":[{"id":"rag","text":"RAG retrieves context before generation.","source":"guide.md"}]}'

curl -X POST http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What does RAG retrieve?","limit":3}'
```

## CLI

```bash
rag-platform "How does retrieval work?" docs/*.md --limit 4
```

## Tests

The core has no external runtime dependency, so its tests run without network access or API keys.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Evaluation semantics

The built-in metrics are transparent heuristics, not model-based judges.

| Metric | Meaning |
|---|---|
| Keyword coverage | Fraction of expected keywords present in the answer |
| Citation coverage | Fraction of answer content tokens supported by cited excerpts |
| Context precision | Fraction of retrieved chunks sharing tokens with the query |

## Extension points

- implement `Generator` to connect an OpenAI-compatible or local model
- replace `InMemoryVectorStore` with Qdrant, pgvector or another vector database
- replace `DeterministicEmbedder` with a sentence-transformer embedding provider
- add reranking before generation

## Limitations

- the default embedder is intended for deterministic demos and tests, not semantic production quality
- the default generator is extractive and does not synthesize new text
- storage is in memory and resets when the process restarts
- evaluation metrics should be complemented with labelled datasets and model-based checks

## Русское описание

RAG-сервис с ingestion, chunking, воспроизводимым векторным поиском, цитатами и прозрачными офлайн-метриками. Ядро тестируется без сети и платных API.
