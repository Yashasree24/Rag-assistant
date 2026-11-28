from io import BytesIO

from reportlab.pdfgen.canvas import Canvas

from app.ingestion.pdf_loader import PDFKnowledgeBase


def sample_pdf() -> bytes:
    output = BytesIO()
    canvas = Canvas(output)
    canvas.drawString(72, 720, "The Atlas engine stores vectors in ChromaDB.")
    canvas.showPage()
    canvas.drawString(72, 720, "BM25 provides keyword retrieval for the Atlas engine.")
    canvas.save()
    return output.getvalue()


def test_pdf_extracts_pages_and_preserves_page_citations(tmp_path):
    kb = PDFKnowledgeBase(tmp_path, embedder=None, chroma_path=tmp_path / "chroma", chunk_size=50, chunk_overlap=5)
    pdf_id, documents, chunks = kb.extract(sample_pdf(), "atlas.pdf")
    assert len(pdf_id) == 16
    assert len(documents) == 2
    assert len(chunks) == 2
    assert chunks[0].source == "atlas.pdf (page 1)"
    assert chunks[1].metadata["page_number"] == 2
