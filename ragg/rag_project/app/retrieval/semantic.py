from __future__ import annotations

import time
from collections.abc import Sequence

from app.embeddings.embedder import EmbeddingModel
from app.schemas import RetrievalResult
from app.vectorstore.chroma_store import ChromaStore


class SemanticRetriever:
    def __init__(self, embedder: EmbeddingModel, store: ChromaStore | Sequence[ChromaStore]):
        self.embedder = embedder
        self.stores = list(store) if isinstance(store, Sequence) else [store]

    def search(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        started = time.perf_counter()
        embedding = self.embedder.embed_query(query)
        self.embedding_latency_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        results = [result for store in self.stores for result in store.search(embedding, top_k)]
        results.sort(key=lambda item: item.score, reverse=True)
        result = results[:top_k]
        for rank, item in enumerate(result, 1):
            item.rank = rank
        self.vector_search_latency_ms = (time.perf_counter() - started) * 1000
        return result
