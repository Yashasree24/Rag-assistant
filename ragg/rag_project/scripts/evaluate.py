from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.evaluation.retrieval_metrics import evaluate_ranking
from app.pipeline import RAGPipeline


def main() -> None:
    rag = RAGPipeline()
    rows = []
    methods = ("semantic", "bm25", "hybrid_weighted", "hybrid_rrf", "reranked")
    for number, q in enumerate(rag.questions, 1):
        started = time.perf_counter(); stages = rag.retrieve(q.question); elapsed = (time.perf_counter() - started) * 1000
        for method in methods:
            results = stages.get(method, [])
            row = {"question_id": q.question_id, "question_type": q.question_type, "method": method,
                   "answerable": q.answerable, "latency_ms": elapsed}
            for k in (1, 3, 5, 10): row.update(evaluate_ranking([r.document_id for r in results], q.relevant_document_ids, k))
            rows.append(row)
        print(f"Evaluated {number}/{len(rag.questions)}", end="\r")
    settings.evaluation_dir.mkdir(parents=True, exist_ok=True)
    (settings.evaluation_dir / "retrieval_results.json").write_text(json.dumps(rows, indent=2), "utf-8")
    with (settings.evaluation_dir / "retrieval_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows: grouped[row["method"]].append(row)
    summary = {method: {key: sum(r[key] for r in values) / len(values) for key in values[0] if key not in {"question_id", "question_type", "method"} and isinstance(values[0][key], (int, float))} for method, values in grouped.items()}
    (settings.evaluation_dir / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(f"\nSaved {len(rows)} actual evaluation rows to {settings.evaluation_dir}")


if __name__ == "__main__": main()
