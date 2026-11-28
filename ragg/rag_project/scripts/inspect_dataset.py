"""Inspect supported dataset files without assuming their schema.

Usage:
    python scripts/inspect_dataset.py ../dataset
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable


SUPPORTED = {".csv", ".json", ".jsonl", ".txt"}
ROLE_HINTS = {
    "document": ("text", "document", "passage", "content", "body"),
    "question": ("question", "query", "prompt"),
    "answer": ("answer", "response", "gold"),
    "id": ("id", "index", "document_index", "document_id", "passage_id"),
    "source": ("source", "source_url", "url", "title"),
    "relevance": ("relevant", "ground_truth", "document_index", "positive"),
}


def _csv_rows(text: str) -> tuple[list[str], list[dict[str, Any]]]:
    csv.field_size_limit(sys.maxsize)
    reader = csv.DictReader(text.splitlines())
    rows = list(reader)
    return list(reader.fieldnames or []), rows


def _json_rows(text: str, suffix: str) -> tuple[list[str], list[dict[str, Any]]]:
    if suffix == ".jsonl":
        value = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        value = json.loads(text)
        if isinstance(value, dict):
            value = next((v for v in value.values() if isinstance(v, list)), [value])
    rows = [row for row in value if isinstance(row, dict)]
    columns = sorted({key for row in rows for key in row})
    return columns, rows


def _roles(columns: Iterable[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for role, hints in ROLE_HINTS.items():
        matches = [c for c in columns if any(h in c.lower() for h in hints)]
        if matches:
            result[role] = matches
    return result


def inspect_text(name: str, text: str) -> dict[str, Any]:
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        columns, rows = _csv_rows(text)
    elif suffix in {".json", ".jsonl"}:
        columns, rows = _json_rows(text, suffix)
    else:
        columns, rows = ["text"], [{"text": line} for line in text.splitlines() if line.strip()]
    question_col = next((c for c in columns if "question" in c.lower() or "query" in c.lower()), None)
    answer_col = next((c for c in columns if "answer" in c.lower()), None)
    return {
        "file": name,
        "rows": len(rows),
        "columns": columns,
        "detected_roles": _roles(columns),
        "unanswerable_rows": len(rows) if question_col and not answer_col else (
            sum(not str(row.get(answer_col, "")).strip() for row in rows) if answer_col else 0
        ),
        "samples": rows[:5],
    }


def inspect_path(path: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    candidates = [path] if path.is_file() else sorted(path.rglob("*"))
    for candidate in candidates:
        if candidate.suffix.lower() == ".zip":
            with zipfile.ZipFile(candidate) as archive:
                for member in archive.namelist():
                    if Path(member).suffix.lower() in SUPPORTED:
                        text = archive.read(member).decode("utf-8-sig", errors="replace")
                        reports.append(inspect_text(f"{candidate.name}!{member}", text))
        elif candidate.is_file() and candidate.suffix.lower() in SUPPORTED:
            reports.append(inspect_text(str(candidate), candidate.read_text("utf-8-sig", errors="replace")))
    return reports


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Inspect RAG dataset files and infer their roles.")
    parser.add_argument("path", nargs="?", default="dataset", type=Path)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()
    if not args.path.exists():
        raise SystemExit(f"Dataset path does not exist: {args.path}")
    reports = inspect_path(args.path)
    if not reports:
        raise SystemExit(f"No supported CSV/JSON/JSONL/TXT files found in {args.path}")
    if args.json:
        print(json.dumps(reports, indent=2, ensure_ascii=False))
        return
    for report in reports:
        print(f"\n{report['file']}")
        print(f"  rows: {report['rows']}")
        print(f"  columns: {', '.join(report['columns'])}")
        print(f"  detected roles: {json.dumps(report['detected_roles'])}")
        print(f"  unanswerable rows: {report['unanswerable_rows']}")
        print("  five samples:")
        for sample in report["samples"]:
            preview = {k: (str(v)[:180] + "..." if len(str(v)) > 180 else v) for k, v in sample.items()}
            print(f"    {json.dumps(preview, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
