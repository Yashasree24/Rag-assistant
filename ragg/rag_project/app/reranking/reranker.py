from __future__ import annotations

from app.schemas import RetrievalResult


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str | None = None):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers to use the BGE reranker") from exc
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, candidates: list[RetrievalResult], top_k: int = 5) -> list[RetrievalResult]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.text) for c in candidates])
        results = []
        for item, score in zip(candidates, scores):
            results.append(RetrievalResult(item.chunk_id, item.document_id, item.text, item.source,
                                           float(score), metadata={**item.metadata, "reranker_score": float(score)}))
        results.sort(key=lambda r: r.score, reverse=True)
        for rank, item in enumerate(results[:top_k], 1): item.rank = rank
        return results[:top_k]
