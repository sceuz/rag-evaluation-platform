"""Command-line demo for the RAG engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import Document, RagEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("documents", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()

    engine = RagEngine()
    engine.ingest(
        Document(id=path.stem, text=path.read_text(encoding="utf-8"), source=str(path))
        for path in args.documents
    )
    print(json.dumps(engine.answer(args.query, args.limit).to_dict(), ensure_ascii=False, indent=2))
