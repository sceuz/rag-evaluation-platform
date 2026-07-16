import unittest

from rag_platform.core import Document, RagEngine, chunk_document


class RagCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = RagEngine(chunk_size=12, chunk_overlap=3)
        self.engine.ingest(
            [
                Document("python", "FastAPI is a Python framework for building APIs. It uses type hints.", "docs/python"),
                Document("rag", "RAG retrieves relevant context before generating an answer. Citations identify sources.", "docs/rag"),
            ]
        )

    def test_chunking_has_overlap_and_stable_ids(self) -> None:
        chunks = chunk_document(Document("d", "one two three four five six"), size=4, overlap=2)
        self.assertEqual([chunk.id for chunk in chunks], ["d:0", "d:1"])
        self.assertEqual(chunks[1].text, "three four five six")

    def test_retrieves_relevant_document_with_citation(self) -> None:
        result = self.engine.answer("How does RAG use context?", limit=1)
        self.assertEqual(result.citations[0].document_id, "rag")
        self.assertEqual(result.citations[0].source, "docs/rag")
        self.assertIn("context", result.answer.lower())

    def test_evaluation_is_bounded(self) -> None:
        result = self.engine.answer("RAG citations", limit=2)
        metrics = self.engine.evaluate(result, ["rag", "citations"])
        for value in (metrics.keyword_coverage, metrics.citation_coverage, metrics.context_precision):
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_rejects_blank_query(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.answer("   ")


if __name__ == "__main__":
    unittest.main()
