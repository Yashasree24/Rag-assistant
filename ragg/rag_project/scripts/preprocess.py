from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.chunking import TextChunker
from app.config import settings
from app.ingestion import DatasetLoader


def main() -> None:
    settings.ensure_dirs()
    documents, questions = DatasetLoader(settings.raw_data_dir).load()
    chunks = TextChunker(settings.chunk_size, settings.chunk_overlap, settings.chunk_strategy).chunk_documents(documents)
    (settings.processed_dir / "documents.json").write_text(json.dumps([d.to_dict() for d in documents], indent=2), encoding="utf-8")
    (settings.processed_dir / "questions.json").write_text(json.dumps([q.to_dict() for q in questions], indent=2), encoding="utf-8")
    (settings.processed_dir / "chunks.json").write_text(json.dumps([c.to_dict() for c in chunks], indent=2), encoding="utf-8")
    print(f"Processed {len(documents)} documents, {len(questions)} questions, and {len(chunks)} chunks.")


if __name__ == "__main__": main()
