from app.chunking import TextChunker
from app.schemas import Document


def test_chunk_traceability_and_overlap():
    doc = Document("doc_1", "passage_1", " ".join(f"word{i}" for i in range(25)), "source")
    chunks = TextChunker(10, 2, "fixed").chunk_document(doc)
    assert len(chunks) == 3
    assert all(c.document_id == "doc_1" and c.source == "source" for c in chunks)
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
