from __future__ import annotations

from functools import lru_cache

import shutil
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import settings
from app.database import QueryLogger
from app.pipeline import RAGPipeline


app = FastAPI(title="Hybrid RAG with Citation Verification", version="1.0.0")


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    retrieval_method: str = "hybrid_weighted"
    top_k: int | None = Field(default=None, ge=1, le=100)
    pdf_id: str | None = None
    pdf_ids: list[str] | None = Field(default=None, max_length=20)

    def selected_pdf_ids(self) -> list[str] | None:
        if self.pdf_ids is not None and self.pdf_id is not None and self.pdf_id not in self.pdf_ids:
            raise ValueError("Use either pdf_id or pdf_ids, or include pdf_id in pdf_ids")
        selected = self.pdf_ids if self.pdf_ids is not None else ([self.pdf_id] if self.pdf_id else None)
        if selected is not None and not selected:
            raise ValueError("Select at least one uploaded PDF")
        return list(dict.fromkeys(selected)) if selected else None


@lru_cache(maxsize=1)
def pipeline() -> RAGPipeline: return RAGPipeline()


@app.get("/health")
def health(): return {"status": "ok", "models_loaded": pipeline.cache_info().currsize > 0}


@app.get("/stats")
def stats(): return QueryLogger(settings.sqlite_path).stats()


@app.post("/query")
def query(request: QueryRequest):
    try: return pipeline().query(request.query, request.retrieval_method, request.top_k,
                                 pdf_ids=request.selected_pdf_ids())
    except (ValueError, RuntimeError) as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/retrieve")
def retrieve(request: QueryRequest):
    try:
        selected_pdf_ids = request.selected_pdf_ids()
        results = (pipeline().retrieve_pdf(request.query, selected_pdf_ids, request.retrieval_method, request.top_k)
                   if selected_pdf_ids else pipeline().retrieve(request.query, request.retrieval_method, request.top_k))
        return {name: [r.to_dict() for r in rows] for name, rows in results.items()}
    except (ValueError, RuntimeError) as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    """Upload a CSV or ZIP into data/raw; preprocessing/indexing stay explicit operations."""
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in {".csv", ".zip"}:
        raise HTTPException(status_code=415, detail="Only CSV and ZIP datasets are supported")
    destination = settings.raw_data_dir / name
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as target:
        shutil.copyfileobj(file.file, target)
    extracted = []
    if destination.suffix.lower() == ".zip":
        with zipfile.ZipFile(destination) as archive:
            for member in archive.infolist():
                member_name = Path(member.filename).name
                if member.is_dir() or not member_name.lower().endswith(".csv"):
                    continue
                target = settings.raw_data_dir / member_name
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                extracted.append(member_name)
    pipeline.cache_clear()
    return {"saved": name, "extracted": extracted,
            "next_steps": ["python scripts/preprocess.py", "python scripts/build_index.py"]}


@app.post("/upload/pdf")
def upload_pdf(file: UploadFile = File(...)):
    name = Path(file.filename or "document.pdf").name
    if Path(name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are supported")
    data = file.file.read(50 * 1024 * 1024 + 1)
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF exceeds the 50 MB upload limit")
    try:
        return pipeline().index_pdf(data, name)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/pdfs")
def list_pdfs():
    manifests = []
    for path in sorted(settings.uploads_dir.glob("*/manifest.json")):
        try: manifests.append(__import__("json").loads(path.read_text("utf-8")))
        except (OSError, ValueError): continue
    return {"pdfs": manifests}


@app.post("/evaluate")
def evaluate_info(): return {"message": "Run python scripts/evaluate.py to execute the benchmark."}


@app.get("/experiments")
def experiments():
    path = settings.evaluation_dir / "retrieval_results.json"
    return {"results": []} if not path.exists() else {"results": __import__("json").loads(path.read_text("utf-8"))}
