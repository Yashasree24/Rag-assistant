from __future__ import annotations

import math


def evaluate_ranking(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> dict[str, float]:
    retrieved, relevant = retrieved_ids[:k], set(relevant_ids)
    hits = [1 if item in relevant else 0 for item in retrieved]
    hit_count = sum(hits)
    precision = hit_count / k
    recall = hit_count / len(relevant) if relevant else (1.0 if not retrieved else 0.0)
    reciprocal_rank = next((1.0 / i for i, hit in enumerate(hits, 1) if hit), 0.0)
    average_precision = sum(sum(hits[:i]) / i for i, hit in enumerate(hits, 1) if hit) / max(1, len(relevant))
    dcg = sum(hit / math.log2(i + 1) for i, hit in enumerate(hits, 1))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return {f"precision@{k}": precision, f"recall@{k}": recall, "mrr": reciprocal_rank,
            "map": average_precision, f"ndcg@{k}": dcg / ideal if ideal else 0.0,
            "hit_rate": float(hit_count > 0)}
