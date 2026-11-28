from __future__ import annotations

import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.evaluation.retrieval_metrics import evaluate_ranking
from app.pipeline import RAGPipeline
from app.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion


def main() -> None:
    rag = RAGPipeline()
    measurements = defaultdict(list)
    for i, question in enumerate(rag.questions, 1):
        started = time.perf_counter()
        semantic = rag.semantic.search(question.question, settings.candidate_pool)
        bm25 = rag.bm25.search(question.question, settings.candidate_pool)
        variants = {
            "full": rag.reranker.rerank(question.question, weighted_fusion(question.question, semantic, bm25, settings.hybrid_alpha, settings.keyword_boost_weight), settings.rerank_top_k),
            "without_bm25": rag.reranker.rerank(question.question, semantic, settings.rerank_top_k),
            "without_semantic": rag.reranker.rerank(question.question, bm25, settings.rerank_top_k),
            "without_keyword_boost": rag.reranker.rerank(question.question, weighted_fusion(question.question, semantic, bm25, settings.hybrid_alpha, 0), settings.rerank_top_k),
            "without_rrf": weighted_fusion(question.question, semantic, bm25, settings.hybrid_alpha, settings.keyword_boost_weight)[:settings.rerank_top_k],
            "without_reranker": reciprocal_rank_fusion(semantic, bm25, settings.rrf_k)[:settings.rerank_top_k],
        }
        elapsed = (time.perf_counter() - started) * 1000
        for name, results in variants.items():
            values = evaluate_ranking([r.document_id for r in results], question.relevant_document_ids, settings.rerank_top_k)
            values["latency_ms"] = elapsed
            measurements[name].append(values)
        print(f"Ablation {i}/{len(rag.questions)}", end="\r")
    rows = []
    for name, values in measurements.items():
        row = {"configuration": name}
        for key in values[0]: row[key] = sum(v[key] for v in values) / len(values)
        row["answer_relevance"] = "unavailable_without_generation"
        row["grounding_score"] = "unavailable_without_generation"
        row["citation_coverage"] = "unavailable_without_generation"
        rows.append(row)
    path = settings.evaluation_dir / "ablation_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved actual ablation results to {path}")


if __name__ == "__main__": main()
