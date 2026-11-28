from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.embeddings import EmbeddingModel
from app.pipeline import read_chunks
from app.vectorstore import ChromaStore


def main() -> None:
    path = settings.processed_dir / "chunks.json"
    if not path.exists(): raise SystemExit("Run scripts/preprocess.py first")
    chunks = read_chunks(path)
    started = time.perf_counter()
    embedder = EmbeddingModel(settings.embedding_model, settings.normalize_embeddings)
    embeddings = embedder.embed_documents([c.text for c in chunks], settings.batch_size)
    store = ChromaStore(settings.chroma_path, settings.collection_name)
    store.add_documents(chunks, embeddings)
    print({**store.get_collection_stats(), "device": embedder.device,
           "embedding_latency_ms": round((time.perf_counter() - started) * 1000, 3)})


if __name__ == "__main__": main()
