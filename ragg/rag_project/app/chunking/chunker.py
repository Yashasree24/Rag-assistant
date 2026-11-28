from __future__ import annotations

import re

from app.schemas import Chunk, Document


class TextChunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 50, strategy: str = "sentence"):
        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
        if strategy not in {"fixed", "sentence", "paragraph"}:
            raise ValueError("strategy must be fixed, sentence, or paragraph")
        self.chunk_size, self.overlap, self.strategy = chunk_size, overlap, strategy

    @staticmethod
    def _tokens_with_spans(text: str) -> list[tuple[str, int, int]]:
        return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def _fixed_spans(self, text: str) -> list[tuple[int, int]]:
        tokens = self._tokens_with_spans(text)
        spans, step = [], self.chunk_size - self.overlap
        for start_i in range(0, len(tokens), step):
            window = tokens[start_i:start_i + self.chunk_size]
            if not window:
                break
            spans.append((window[0][1], window[-1][2]))
            if start_i + self.chunk_size >= len(tokens):
                break
        return spans

    def _unit_spans(self, text: str) -> list[tuple[int, int]]:
        pattern = r"[^.!?]+(?:[.!?]+|$)" if self.strategy == "sentence" else r"[^\n]+(?:\n+|$)"
        units = [(m.start(), m.end()) for m in re.finditer(pattern, text) if m.group().strip()]
        spans: list[tuple[int, int]] = []
        i = 0
        while i < len(units):
            start, end, words, j = units[i][0], units[i][1], 0, i
            while j < len(units):
                candidate = len(text[units[j][0]:units[j][1]].split())
                if words and words + candidate > self.chunk_size:
                    break
                words += candidate
                end = units[j][1]
                j += 1
                if words >= self.chunk_size:
                    break
            spans.append((start, end))
            if j >= len(units):
                break
            kept, next_i = 0, j
            # Walk backwards only far enough to retain the requested overlap.
            while next_i > i + 1 and kept < self.overlap:
                next_i -= 1
                kept += len(text[units[next_i][0]:units[next_i][1]].split())
            i = max(i + 1, next_i)
        return spans

    def chunk_document(self, document: Document) -> list[Chunk]:
        spans = self._fixed_spans(document.text) if self.strategy == "fixed" else self._unit_spans(document.text)
        chunks = []
        for index, (start, end) in enumerate(spans):
            text = document.text[start:end].strip()
            if text:
                chunks.append(Chunk(
                    chunk_id=f"{document.document_id}_chunk_{index}", document_id=document.document_id,
                    passage_id=document.passage_id, text=text, source=document.source,
                    start_position=start, end_position=end,
                    metadata={**document.metadata, "dataset_split": document.dataset_split,
                              "document_type": document.document_type, "chunk_index": index},
                ))
        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        return [chunk for doc in documents for chunk in self.chunk_document(doc)]
