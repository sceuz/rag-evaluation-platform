"""FastAPI transport for the RAG core."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .core import Document, RagEngine


app = FastAPI(title="RAG Evaluation Platform", version="1.0.0")
engine = RagEngine()


class DocumentInput(BaseModel):
    id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1)
    source: str | None = None


class IngestRequest(BaseModel):
    documents: list[DocumentInput] = Field(min_length=1, max_length=100)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=4, ge=1, le=20)


class EvaluationRequest(QueryRequest):
    expected_keywords: list[str] = Field(default_factory=list, max_length=100)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "chunks": len(engine.store)}


@app.post("/v1/documents")
def ingest(payload: IngestRequest) -> dict[str, int]:
    documents = [Document(**item.model_dump()) for item in payload.documents]
    return {"chunks_upserted": engine.ingest(documents)}


@app.post("/v1/query")
def query(payload: QueryRequest) -> dict[str, object]:
    try:
        return engine.answer(payload.query, limit=payload.limit).to_dict()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/v1/evaluate")
def evaluate(payload: EvaluationRequest) -> dict[str, object]:
    result = engine.answer(payload.query, limit=payload.limit)
    metrics = engine.evaluate(result, payload.expected_keywords)
    return {"result": result.to_dict(), "metrics": asdict(metrics)}
