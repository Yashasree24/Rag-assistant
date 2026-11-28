from __future__ import annotations

import json
import time
from pathlib import Path

from app.config import Settings, settings
from app.database import QueryLogger
from app.generation.llm import create_llm
from app.generation.prompt_builder import ABSTENTION, build_prompt
from app.ingestion.loader import DatasetLoader
from app.ingestion.pdf_loader import PDFKnowledgeBase
from app.retrieval.bm25 import BM25Retriever
from app.schemas import Chunk
from app.verification import CitationVerifier, extract_claims, grounding_metrics


def _elapsed(start: float) -> float: return round((time.perf_counter() - start) * 1000, 3)


def read_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


class RAGPipeline:
    def __init__(self, config: Settings = settings, load_models: bool = True):
        self.config = config
        self.config.ensure_dirs()
        self.documents, self.questions = DatasetLoader(config.raw_data_dir).load()
        chunks_path = config.processed_dir / "chunks.json"
        if not chunks_path.exists():
            raise RuntimeError("Processed chunks are missing. Run: python scripts/preprocess.py")
        self.chunks = read_chunks(chunks_path)
        self.bm25 = BM25Retriever(self.chunks)
        self.logger = QueryLogger(config.sqlite_path)
        self.logger.log_documents(self.documents, self.chunks)
        self.embedder = self.store = self.semantic = self.hybrid = self.reranker = None
        if load_models:
            from app.embeddings import EmbeddingModel
            from app.retrieval import HybridRetriever, SemanticRetriever
            from app.reranking import CrossEncoderReranker
            from app.vectorstore import ChromaStore
            self.embedder = EmbeddingModel(config.embedding_model, config.normalize_embeddings)
            self.store = ChromaStore(config.chroma_path, config.collection_name)
            if self.store.get_collection_stats()["embeddings"] == 0:
                raise RuntimeError("Vector index is empty. Run: python scripts/build_index.py")
            self.semantic = SemanticRetriever(self.embedder, self.store)
            self.hybrid = HybridRetriever(self.semantic, self.bm25, config.hybrid_alpha, config.keyword_boost_weight, config.rrf_k)
            self.reranker = CrossEncoderReranker(config.reranker_model)
            self.pdfs = PDFKnowledgeBase(config.uploads_dir, self.embedder, config.chroma_path,
                                         config.chunk_size, config.chunk_overlap, config.batch_size)

    def index_pdf(self, data: bytes, filename: str) -> dict:
        if self.embedder is None:
            raise RuntimeError("Dense models are not loaded")
        return self.pdfs.index(data, filename)

    def retrieve_pdf(self, query: str, pdf_id: str | list[str], method: str = "hybrid_weighted",
                     top_k: int | None = None) -> dict:
        from app.retrieval import HybridRetriever, SemanticRetriever
        from app.vectorstore import ChromaStore
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if self.embedder is None:
            raise RuntimeError("Dense models are not loaded")
        top_k = top_k or self.config.top_k
        pdf_ids = list(dict.fromkeys([pdf_id] if isinstance(pdf_id, str) else pdf_id))
        if not pdf_ids:
            raise ValueError("Select at least one uploaded PDF")
        chunks = [chunk for selected_id in pdf_ids for chunk in self.pdfs.load_chunks(selected_id)]
        stores = [ChromaStore(self.config.chroma_path, self.pdfs.manifest(selected_id)["collection"])
                  for selected_id in pdf_ids]
        semantic = SemanticRetriever(self.embedder, stores)
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(semantic, bm25, self.config.hybrid_alpha,
                                 self.config.keyword_boost_weight, self.config.rrf_k)
        if method == "bm25":
            started = time.perf_counter()
            result = {"bm25": bm25.search(query, top_k)}
            self.last_retrieval_latency = {"bm25_ms": _elapsed(started), "reranking_ms": 0.0}
            return result
        stages = hybrid.search_all(query, top_k, self.config.candidate_pool)
        candidates = stages.get(method, stages["hybrid_weighted"])
        started = time.perf_counter()
        stages["reranked"] = self.reranker.rerank(query, candidates, self.config.rerank_top_k)
        self.last_retrieval_latency = {**hybrid.last_latency, "reranking_ms": _elapsed(started)}
        return stages

    def retrieve(self, query: str, method: str = "hybrid_weighted", top_k: int | None = None) -> dict:
        if not query.strip(): raise ValueError("Query cannot be empty")
        top_k = top_k or self.config.top_k
        if method == "bm25":
            started = time.perf_counter()
            result = {"bm25": self.bm25.search(query, top_k)}
            self.last_retrieval_latency = {"bm25_ms": _elapsed(started), "reranking_ms": 0.0}
            return result
        if self.hybrid is None: raise RuntimeError("Dense models are not loaded")
        stages = self.hybrid.search_all(query, top_k, self.config.candidate_pool)
        candidates = stages.get(method, stages["hybrid_weighted"])
        started = time.perf_counter()
        stages["reranked"] = self.reranker.rerank(query, candidates, self.config.rerank_top_k)
        self.last_retrieval_latency = {**self.hybrid.last_latency, "reranking_ms": _elapsed(started)}
        return stages

    def query(self, query: str, method: str = "hybrid_weighted", top_k: int | None = None,
              pdf_id: str | None = None, pdf_ids: list[str] | None = None) -> dict:
        total_start, latency = time.perf_counter(), {}
        selected_pdf_ids = list(dict.fromkeys(pdf_ids or ([pdf_id] if pdf_id else [])))
        started = time.perf_counter()
        stages = self.retrieve_pdf(query, selected_pdf_ids, method, top_k) if selected_pdf_ids else self.retrieve(query, method, top_k)
        latency["retrieval_ms"] = _elapsed(started)
        latency.update(getattr(self, "last_retrieval_latency", {}))
        evidence = stages.get("reranked") or stages.get(method) or next(iter(stages.values()))
        # Hybrid normalized scores provide a calibrated pre-reranking abstention signal.
        confidence_source = stages.get(method, evidence)
        confidence = max((r.score for r in confidence_source), default=0.0)
        answerable = bool(evidence) and confidence >= self.config.answerability_threshold
        if answerable:
            started = time.perf_counter()
            llm = create_llm(self.config.llm_provider, self.config.llm_model, self.config.groq_api_key, self.config.ollama_url)
            answer = llm.generate(build_prompt(query, evidence)); latency["llm_ms"] = _elapsed(started)
        else:
            answer, latency["llm_ms"] = ABSTENTION, 0.0
        started = time.perf_counter()
        claims = extract_claims(answer)
        verifier = CitationVerifier(self.embedder, supported_threshold=self.config.grounding_threshold,
                                    partial_threshold=self.config.partial_threshold)
        audits = verifier.verify(claims, evidence)
        grounding = grounding_metrics(audits, verifier.citation_coverage(answer, len(claims)))
        latency["verification_ms"] = _elapsed(started); latency["total_ms"] = _elapsed(total_start)
        payload = {"query": query, "answer": answer, "answerable": answerable, "confidence": confidence,
                   "source_scope": "uploaded_pdf" if selected_pdf_ids else "dataset",
                   "pdf_id": selected_pdf_ids[0] if len(selected_pdf_ids) == 1 else None,
                   "pdf_ids": selected_pdf_ids,
                   "reason": "Sufficient retrieved evidence" if answerable else "Maximum retrieval score below threshold",
                   "citations": [{"index": i, "chunk_id": r.chunk_id, "document_id": r.document_id,
                                  "source": r.source, "text": r.text} for i, r in enumerate(evidence, 1)],
                   "retrieval_method": method,
                   "retrieval": {name: [r.to_dict() for r in values] for name, values in stages.items()},
                   "reranked_chunks": [r.to_dict() for r in evidence], "claims": audits,
                   "grounding": grounding, "latency": latency}
        payload["query_id"] = self.logger.log_query(payload)
        return payload
