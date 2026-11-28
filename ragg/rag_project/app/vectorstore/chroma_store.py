from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from app.schemas import Chunk, RetrievalResult


class ChromaStore:
    def __init__(self, path: str | Path, collection_name: str):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Install chromadb to use the persistent vector store") from exc
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks: Sequence[Chunk], embeddings: np.ndarray, batch_size: int = 500) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts differ")
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = embeddings[start:start + batch_size]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch], documents=[c.text for c in batch],
                embeddings=vectors.tolist(),
                metadatas=[{"document_id": c.document_id, "passage_id": c.passage_id,
                            "source": c.source, "start_position": c.start_position,
                            "end_position": c.end_position} for c in batch],
            )

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> list[RetrievalResult]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k)
        output = []
        for rank, (chunk_id, text, meta, distance) in enumerate(zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ), 1):
            output.append(RetrievalResult(
                chunk_id=chunk_id, document_id=meta["document_id"], text=text,
                source=meta.get("source", ""), score=max(0.0, 1.0 - float(distance)),
                rank=rank, metadata={**meta, "similarity_score": max(0.0, 1.0 - float(distance))},
            ))
        return output

    def delete_collection(self) -> None:
        self.client.delete_collection(self.collection_name)

    def get_collection_stats(self) -> dict[str, object]:
        return {"collection": self.collection_name, "embeddings": self.collection.count()}
