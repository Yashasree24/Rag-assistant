from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


ROOT = Path(__file__).resolve().parents[1]
if load_dotenv:
    load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    raw_data_dir: Path = Path(os.getenv("RAW_DATA_DIR", ROOT / "data" / "raw"))
    processed_dir: Path = Path(os.getenv("PROCESSED_DIR", ROOT / "data" / "processed"))
    evaluation_dir: Path = Path(os.getenv("EVALUATION_DIR", ROOT / "data" / "evaluation"))
    chroma_path: Path = Path(os.getenv("CHROMA_PATH", ROOT / "data" / "chroma"))
    sqlite_path: Path = Path(os.getenv("SQLITE_PATH", ROOT / "data" / "rag.db"))
    uploads_dir: Path = Path(os.getenv("UPLOADS_DIR", ROOT / "data" / "uploads"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq")
    llm_model: str = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    chunk_strategy: str = os.getenv("CHUNK_STRATEGY", "sentence")
    top_k: int = int(os.getenv("TOP_K", "10"))
    candidate_pool: int = int(os.getenv("CANDIDATE_POOL", "20"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "5"))
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.6"))
    keyword_boost_weight: float = float(os.getenv("KEYWORD_BOOST_WEIGHT", "0.1"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    grounding_threshold: float = float(os.getenv("GROUNDING_THRESHOLD", "0.65"))
    partial_threshold: float = float(os.getenv("PARTIAL_THRESHOLD", "0.4"))
    answerability_threshold: float = float(os.getenv("ANSWERABILITY_THRESHOLD", "0.25"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "32"))
    collection_name: str = os.getenv("CHROMA_COLLECTION", "single_topic_rag")
    normalize_embeddings: bool = _bool("NORMALIZE_EMBEDDINGS", True)

    def ensure_dirs(self) -> None:
        for path in (self.raw_data_dir, self.processed_dir, self.evaluation_dir, self.chroma_path, self.uploads_dir):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
