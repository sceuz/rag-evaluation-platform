"""Dependency-free retrieval, generation and evaluation core."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import re
from typing import Iterable, Protocol


TOKEN_RE = re.compile(r"[\w-]+", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def tokens(text: str) -> list[str]:
    return [value.lower() for value in TOKEN_RE.findall(text)]


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    source: str | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_id: str
    text: str
    source: str | None
    position: int


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    document_id: str
    chunk_id: str
    source: str | None
    score: float
    excerpt: str


@dataclass(frozen=True, slots=True)
class RagAnswer:
    query: str
    answer: str
    citations: tuple[Citation, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": [asdict(item) for item in self.citations],
        }


@dataclass(frozen=True, slots=True)
class Evaluation:
    keyword_coverage: float
    citation_coverage: float
    context_precision: float


def chunk_document(document: Document, size: int = 120, overlap: int = 20) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    words = document.text.split()
    if not words:
        return []
    step = size - overlap
    result: list[Chunk] = []
    for position, start in enumerate(range(0, len(words), step)):
        part = words[start : start + size]
        if not part:
            break
        result.append(
            Chunk(
                id=f"{document.id}:{position}",
                document_id=document.id,
                text=" ".join(part),
                source=document.source,
                position=position,
            )
        )
        if start + size >= len(words):
            break
    return result


class DeterministicEmbedder:
    """Feature-hashing embedder for reproducible local runs and tests."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be at least 16")
        self.dimensions = dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        vector = [0.0] * self.dimensions
        for token in tokens(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return tuple(vector)
        return tuple(value / norm for value in vector)


def cosine(left: Iterable[float], right: Iterable[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class InMemoryVectorStore:
    def __init__(self, embedder: DeterministicEmbedder | None = None) -> None:
        self.embedder = embedder or DeterministicEmbedder()
        self._items: dict[str, tuple[Chunk, tuple[float, ...]]] = {}

    def upsert(self, chunks: Iterable[Chunk]) -> int:
        count = 0
        for chunk in chunks:
            self._items[chunk.id] = (chunk, self.embedder.embed(chunk.text))
            count += 1
        return count

    def search(self, query: str, limit: int = 4) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        query_vector = self.embedder.embed(query)
        ranked = [
            SearchHit(chunk=chunk, score=cosine(query_vector, vector))
            for chunk, vector in self._items.values()
        ]
        ranked.sort(key=lambda item: (-item.score, item.chunk.id))
        return ranked[:limit]

    def __len__(self) -> int:
        return len(self._items)


class Generator(Protocol):
    def generate(self, query: str, contexts: list[SearchHit]) -> str: ...


class ExtractiveGenerator:
    """Offline generator that selects query-relevant sentences from context."""

    def generate(self, query: str, contexts: list[SearchHit]) -> str:
        query_tokens = set(tokens(query))
        candidates: list[tuple[int, str]] = []
        for hit in contexts:
            for sentence in SENTENCE_RE.split(hit.chunk.text):
                sentence = sentence.strip()
                if sentence:
                    overlap = len(query_tokens.intersection(tokens(sentence)))
                    candidates.append((overlap, sentence))
        candidates.sort(key=lambda item: (-item[0], -len(item[1])))
        selected = [sentence for score, sentence in candidates if score > 0][:3]
        if not selected:
            selected = [hit.chunk.text for hit in contexts[:1]]
        return " ".join(selected) if selected else "No relevant context was found."


class RagEngine:
    def __init__(
        self,
        store: InMemoryVectorStore | None = None,
        generator: Generator | None = None,
        chunk_size: int = 120,
        chunk_overlap: int = 20,
    ) -> None:
        self.store = store or InMemoryVectorStore()
        self.generator = generator or ExtractiveGenerator()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest(self, documents: Iterable[Document]) -> int:
        chunks: list[Chunk] = []
        for document in documents:
            chunks.extend(chunk_document(document, self.chunk_size, self.chunk_overlap))
        return self.store.upsert(chunks)

    def answer(self, query: str, limit: int = 4) -> RagAnswer:
        if not query.strip():
            raise ValueError("query must not be blank")
        hits = self.store.search(query, limit=limit)
        answer = self.generator.generate(query, hits)
        citations = tuple(
            Citation(
                document_id=hit.chunk.document_id,
                chunk_id=hit.chunk.id,
                source=hit.chunk.source,
                score=round(hit.score, 6),
                excerpt=hit.chunk.text[:240],
            )
            for hit in hits
        )
        return RagAnswer(query=query, answer=answer, citations=citations)

    def evaluate(self, result: RagAnswer, expected_keywords: Iterable[str]) -> Evaluation:
        expected = {item.lower() for item in expected_keywords if item.strip()}
        answer_tokens = set(tokens(result.answer))
        keyword_coverage = len(expected.intersection(answer_tokens)) / len(expected) if expected else 1.0
        cited_tokens = set(tokens(" ".join(item.excerpt for item in result.citations)))
        answer_content = answer_tokens - {"the", "a", "an", "and", "or", "is", "to", "of"}
        citation_coverage = (
            len(answer_content.intersection(cited_tokens)) / len(answer_content)
            if answer_content
            else 1.0
        )
        query_tokens = set(tokens(result.query))
        relevant = sum(
            bool(query_tokens.intersection(tokens(citation.excerpt)))
            for citation in result.citations
        )
        context_precision = relevant / len(result.citations) if result.citations else 0.0
        return Evaluation(
            keyword_coverage=round(keyword_coverage, 6),
            citation_coverage=round(citation_coverage, 6),
            context_precision=round(context_precision, 6),
        )
