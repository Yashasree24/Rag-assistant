from __future__ import annotations

import math
import re
from collections import Counter

from app.schemas import Chunk, RetrievalResult


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)?", text.lower())


class BM25Retriever:
    """Dependency-free Okapi BM25 with deterministic tokenization."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tokens = [tokenize(c.text) for c in chunks]
        self.tfs = [Counter(tokens) for tokens in self.tokens]
        self.avgdl = sum(map(len, self.tokens)) / max(1, len(self.tokens))
        df = Counter(term for terms in self.tfs for term in terms)
        n = len(chunks)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def _score(self, query_tokens: list[str], index: int) -> float:
        tf, dl = self.tfs[index], len(self.tokens[index])
        score = 0.0
        for term in set(query_tokens):
            freq = tf.get(term, 0)
            if not freq:
                continue
            denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / denom
        return score

    def search(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        query_tokens = tokenize(query)
        scored = sorted(((self._score(query_tokens, i), i) for i in range(len(self.chunks))), reverse=True)
        results = []
        for score, i in scored[:top_k]:
            if score <= 0:
                continue
            c = self.chunks[i]
            results.append(RetrievalResult(
                c.chunk_id, c.document_id, c.text, c.source, float(score), len(results) + 1,
                {**c.metadata, "bm25_score": float(score)},
            ))
        return results
