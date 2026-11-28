from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    document_id: str
    passage_id: str
    text: str
    source: str
    dataset_split: str = "corpus"
    document_type: str = "document"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Question:
    question_id: str
    document_id: str
    question: str
    answer: str | None
    question_type: str
    answerable: bool

    @property
    def relevant_document_ids(self) -> list[str]:
        return [self.document_id] if self.answerable else []

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["relevant_document_ids"] = self.relevant_document_ids
        return value


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    passage_id: str
    text: str
    source: str
    start_position: int
    end_position: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    chunk_id: str
    document_id: str
    text: str
    source: str
    score: float
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
