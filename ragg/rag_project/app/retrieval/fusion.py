from __future__ import annotations

from app.retrieval.bm25 import tokenize
from app.schemas import RetrievalResult


def _minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi == lo:
        return {key: 1.0 for key in values}
    return {key: (value - lo) / (hi - lo) for key, value in values.items()}


def keyword_boost(query: str, text: str, weight: float = 0.1) -> float:
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    overlap = query_terms & set(tokenize(text))
    return weight * len(overlap) / len(query_terms)


def weighted_fusion(query: str, semantic: list[RetrievalResult], bm25: list[RetrievalResult],
                    alpha: float = 0.6, boost_weight: float = 0.1) -> list[RetrievalResult]:
    items = {r.chunk_id: r for r in [*semantic, *bm25]}
    sem = _minmax({r.chunk_id: r.score for r in semantic})
    sparse = _minmax({r.chunk_id: r.score for r in bm25})
    output = []
    for chunk_id, item in items.items():
        boost = keyword_boost(query, item.text, boost_weight)
        score = alpha * sem.get(chunk_id, 0) + (1 - alpha) * sparse.get(chunk_id, 0) + boost
        output.append(RetrievalResult(
            item.chunk_id, item.document_id, item.text, item.source, score, metadata={
                **item.metadata, "semantic_normalized": sem.get(chunk_id, 0),
                "bm25_normalized": sparse.get(chunk_id, 0), "keyword_boost": boost,
                "hybrid_score": score,
            }
        ))
    output.sort(key=lambda r: r.score, reverse=True)
    for i, result in enumerate(output, 1): result.rank = i
    return output


def reciprocal_rank_fusion(semantic: list[RetrievalResult], bm25: list[RetrievalResult], k: int = 60) -> list[RetrievalResult]:
    items, scores = {}, {}
    for ranking in (semantic, bm25):
        for rank, item in enumerate(ranking, 1):
            items[item.chunk_id] = item
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
    output = [RetrievalResult(v.chunk_id, v.document_id, v.text, v.source, scores[key], metadata={**v.metadata, "rrf_score": scores[key]}) for key, v in items.items()]
    output.sort(key=lambda r: r.score, reverse=True)
    for i, result in enumerate(output, 1): result.rank = i
    return output
