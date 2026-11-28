from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.evaluation.answer_metrics import exact_match, token_f1
from app.pipeline import RAGPipeline


def main() -> None:
    rag, rows = RAGPipeline(), []
    for i, question in enumerate(rag.questions, 1):
        result = rag.query(question.question)
        rows.append({"question_id": question.question_id, "question_type": question.question_type,
                     "expected_answerable": question.answerable, "predicted_answerable": result["answerable"],
                     "exact_match": exact_match(result["answer"], question.answer) if question.answer else None,
                     "token_f1": token_f1(result["answer"], question.answer) if question.answer else None,
                     "grounding_score": result["grounding"]["grounding_score"],
                     "citation_coverage": result["grounding"]["citation_coverage"],
                     "total_latency_ms": result["latency"]["total_ms"]})
        print(f"Generated {i}/{len(rag.questions)}", end="\r")
    path = settings.evaluation_dir / "answer_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved actual answer results to {path}")


if __name__ == "__main__": main()
