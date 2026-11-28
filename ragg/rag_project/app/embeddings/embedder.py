from __future__ import annotations

from typing import Sequence

import numpy as np


class EmbeddingModel:
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", normalize: bool = True, device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers to use BGE embeddings") from exc
        self.model_name, self.normalize = model_name, normalize
        self.model = SentenceTransformer(model_name, device=device)
        self.device = str(self.model.device)

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return np.asarray(self.model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > batch_size,
        ), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        # BGE retrieval performs best with this query instruction.
        prompt = f"Represent this sentence for searching relevant passages: {query.strip()}"
        return self.embed_documents([prompt], batch_size=1)[0]
