from __future__ import annotations

from pathlib import Path

from app.ingestion.metadata import stable_id
from app.ingestion.parser import normalize_text, read_csv
from app.schemas import Document, Question


class DatasetError(ValueError):
    pass


class DatasetLoader:
    REQUIRED = {
        "documents.csv": {"index", "source_url", "text"},
        "single_passage_answer_questions.csv": {"document_index", "question", "answer"},
        "multi_passage_answer_questions.csv": {"document_index", "question", "answer"},
        "no_answer_questions.csv": {"document_index", "question"},
    }

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    def _load(self, name: str) -> list[dict[str, str]]:
        path = self.data_dir / name
        if not path.exists():
            raise DatasetError(f"Required dataset file is missing: {path}")
        rows = read_csv(path)
        columns = set(rows[0]) if rows else set()
        missing = self.REQUIRED[name] - columns
        if missing:
            raise DatasetError(f"{name} is missing columns: {sorted(missing)}")
        return rows

    def load_documents(self) -> list[Document]:
        rows = self._load("documents.csv")
        seen: set[str] = set()
        documents: list[Document] = []
        for row in rows:
            text = normalize_text(row["text"])
            if not text:
                continue
            fingerprint = stable_id("text", text)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            raw_index = str(row["index"]).strip()
            documents.append(Document(
                document_id=f"doc_{raw_index}",
                passage_id=f"passage_{raw_index}",
                text=text,
                source=row["source_url"].strip(),
                metadata={"original_index": raw_index, "original_text": text},
            ))
        if not documents:
            raise DatasetError("Dataset contains no usable documents")
        return documents

    def load_questions(self) -> list[Question]:
        specs = [
            ("single_passage_answer_questions.csv", "single_passage", True),
            ("multi_passage_answer_questions.csv", "multi_passage", True),
            ("no_answer_questions.csv", "no_answer", False),
        ]
        questions: list[Question] = []
        for filename, kind, answerable in specs:
            for i, row in enumerate(self._load(filename)):
                question = normalize_text(row["question"])
                questions.append(Question(
                    question_id=f"{kind}_{i}",
                    document_id=f"doc_{str(row['document_index']).strip()}",
                    question=question,
                    answer=normalize_text(row.get("answer", "")) or None,
                    question_type=kind,
                    answerable=answerable,
                ))
        return questions

    def load(self) -> tuple[list[Document], list[Question]]:
        documents, questions = self.load_documents(), self.load_questions()
        valid_ids = {d.document_id for d in documents}
        dangling = sorted({q.document_id for q in questions} - valid_ids)
        if dangling:
            raise DatasetError(f"Questions reference unknown documents: {dangling}")
        return documents, questions
