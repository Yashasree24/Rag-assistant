from __future__ import annotations

import re
from collections import Counter

from app.retrieval.bm25 import tokenize
from app.schemas import RetrievalResult


class CitationVerifier:
    def __init__(self, embedder=None, reranker=None, supported_threshold: float = 0.65, partial_threshold: float = 0.4):
        self.embedder, self.reranker = embedder, reranker
        self.supported_threshold, self.partial_threshold = supported_threshold, partial_threshold

    @staticmethod
    def _overlap(claim: str, evidence: str) -> float:
        a, b = Counter(tokenize(claim)), Counter(tokenize(evidence))
        if not a: return 0.0
        return sum((a & b).values()) / sum(a.values())

    @staticmethod
    def cited_indexes(answer: str) -> set[int]:
        return {int(x) for x in re.findall(r"\[(\d+)\]", answer)}

    def verify(self, claims: list[str], evidence: list[RetrievalResult]) -> list[dict]:
        audits = []
        for claim in claims:
            candidates = [(self._overlap(claim, item.text), item) for item in evidence]
            score, best = max(candidates, default=(0.0, None), key=lambda pair: pair[0])
            semantic = 0.0
            if best is not None and self.embedder is not None:
                import numpy as np
                vectors = self.embedder.embed_documents([claim, best.text])
                semantic = float(np.dot(vectors[0], vectors[1]))
            combined = 0.45 * score + 0.55 * max(0.0, semantic) if self.embedder is not None else score
            status = "SUPPORTED" if combined >= self.supported_threshold else (
                "PARTIALLY_SUPPORTED" if combined >= self.partial_threshold else "UNSUPPORTED"
            )
            audits.append({"claim": claim, "status": status, "confidence": round(combined, 6),
                           "evidence_chunk_id": best.chunk_id if best and status != "UNSUPPORTED" else None,
                           "document_id": best.document_id if best and status != "UNSUPPORTED" else None})
        return audits

    def citation_coverage(self, answer: str, claim_count: int) -> float | None:
        if claim_count == 0: return None
        cited_sentences = sum(bool(re.search(r"\[\d+\]", sentence)) for sentence in re.split(r"(?<=[.!?])\s+", answer) if sentence.strip())
        return min(1.0, cited_sentences / claim_count)
