from __future__ import annotations

import json
import time
from pathlib import Path

from app.evaluation.retrieval_metrics import evaluate_ranking


def benchmark_retrievers(questions, retrievers: dict, output: str | Path, ks=(1, 3, 5, 10)) -> list[dict]:
    rows = []
    for question in questions:
        for name, search in retrievers.items():
            started = time.perf_counter()
            results = search(question.question, max(ks))
            latency = (time.perf_counter() - started) * 1000
            ids = [r.document_id for r in results]
            relevant = question.relevant_document_ids
            row = {"question_id": question.question_id, "method": name, "latency_ms": latency}
            for k in ks: row.update(evaluate_ranking(ids, relevant, k))
            rows.append(row)
    Path(output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
