from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

from app.chunking import TextChunker
from app.ingestion.parser import normalize_text
from app.schemas import Chunk, Document


class PDFError(ValueError):
    pass


class PDFKnowledgeBase:
    """Extract, persist, and index user PDFs in isolated collections."""

    def __init__(self, root: str | Path, embedder, chroma_path: str | Path, chunk_size: int = 500,
                 chunk_overlap: int = 50, batch_size: int = 32):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder, self.chroma_path = embedder, chroma_path
        self.chunker = TextChunker(chunk_size, chunk_overlap, "sentence")
        self.batch_size = batch_size

    @staticmethod
    def pdf_id(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()[:16]

    def _directory(self, pdf_id: str) -> Path:
        if not pdf_id or any(c not in "0123456789abcdef" for c in pdf_id):
            raise PDFError("Invalid PDF identifier")
        return self.root / pdf_id

    def extract(self, data: bytes, filename: str) -> tuple[str, list[Document], list[Chunk]]:
        if not data.startswith(b"%PDF-"):
            raise PDFError("The uploaded file is not a valid PDF")
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install pypdf to upload PDF documents") from exc
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise PDFError("Password-protected PDFs are not supported")
        except PDFError:
            raise
        except Exception as exc:
            raise PDFError(f"Could not read PDF: {exc}") from exc
        pdf_id = self.pdf_id(data)
        safe_name = Path(filename).name or f"{pdf_id}.pdf"
        documents = []
        for page_number, page in enumerate(reader.pages, 1):
            text = normalize_text(page.extract_text() or "")
            if not text:
                continue
            documents.append(Document(
                document_id=f"pdf_{pdf_id}_page_{page_number}",
                passage_id=f"page_{page_number}", text=text,
                source=f"{safe_name} (page {page_number})", dataset_split="uploaded_pdf",
                document_type="pdf_page",
                metadata={"pdf_id": pdf_id, "filename": safe_name, "page_number": page_number},
            ))
        if not documents:
            raise PDFError("No extractable text was found. Scanned/image-only PDFs require OCR.")
        return pdf_id, documents, self.chunker.chunk_documents(documents)

    def index(self, data: bytes, filename: str) -> dict:
        from app.vectorstore import ChromaStore
        pdf_id, documents, chunks = self.extract(data, filename)
        directory = self._directory(pdf_id)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "original.pdf").write_bytes(data)
        (directory / "chunks.json").write_text(json.dumps([c.to_dict() for c in chunks], indent=2), encoding="utf-8")
        manifest = {"pdf_id": pdf_id, "filename": Path(filename).name, "pages_with_text": len(documents),
                    "chunks": len(chunks), "collection": f"pdf_{pdf_id}"}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        embeddings = self.embedder.embed_documents([c.text for c in chunks], self.batch_size)
        store = ChromaStore(self.chroma_path, manifest["collection"])
        store.add_documents(chunks, embeddings)
        return manifest

    def load_chunks(self, pdf_id: str) -> list[Chunk]:
        path = self._directory(pdf_id) / "chunks.json"
        if not path.exists():
            raise PDFError("Uploaded PDF was not found. Upload it again.")
        return [Chunk(**row) for row in json.loads(path.read_text(encoding="utf-8"))]

    def manifest(self, pdf_id: str) -> dict:
        path = self._directory(pdf_id) / "manifest.json"
        if not path.exists():
            raise PDFError("Uploaded PDF was not found. Upload it again.")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_pdfs(self) -> list[dict]:
        output = []
        for path in sorted(self.root.glob("*/manifest.json")):
            try:
                output.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return output
