from __future__ import annotations

import time

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion
from app.retrieval.semantic import SemanticRetriever
from app.schemas import RetrievalResult


class HybridRetriever:
    def __init__(self, semantic: SemanticRetriever, bm25: BM25Retriever, alpha: float = 0.6,
                 boost_weight: float = 0.1, rrf_k: int = 60):
        self.semantic, self.bm25 = semantic, bm25
        self.alpha, self.boost_weight, self.rrf_k = alpha, boost_weight, rrf_k

    def search_all(self, query: str, top_k: int = 10, candidate_pool: int = 20) -> dict[str, list[RetrievalResult]]:
        started = time.perf_counter()
        semantic = self.semantic.search(query, candidate_pool)
        semantic_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        bm25 = self.bm25.search(query, candidate_pool)
        bm25_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        weighted = weighted_fusion(query, semantic, bm25, self.alpha, self.boost_weight)
        rrf = reciprocal_rank_fusion(semantic, bm25, self.rrf_k)
        fusion_ms = (time.perf_counter() - started) * 1000
        self.last_latency = {"embedding_ms": getattr(self.semantic, "embedding_latency_ms", None),
                             "semantic_search_ms": getattr(self.semantic, "vector_search_latency_ms", semantic_ms),
                             "bm25_ms": bm25_ms, "fusion_ms": fusion_ms}
        return {"semantic": semantic[:top_k], "bm25": bm25[:top_k],
                "hybrid_weighted": weighted[:candidate_pool], "hybrid_rrf": rrf[:candidate_pool]}
