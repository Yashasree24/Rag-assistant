from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import keyword_boost, reciprocal_rank_fusion, weighted_fusion
from app.schemas import Chunk, RetrievalResult


def chunks():
    return [Chunk("c1", "d1", "p1", "vector database chromadb embeddings", "s", 0, 10),
            Chunk("c2", "d2", "p2", "kobolds in a dark cavern", "s", 0, 10)]


def test_bm25_returns_actual_match():
    result = BM25Retriever(chunks()).search("ChromaDB embeddings", 2)
    assert result[0].chunk_id == "c1" and result[0].metadata["bm25_score"] > 0


def test_fusion_and_keyword_boost():
    a = RetrievalResult("c1", "d1", "chromadb embeddings", "s", .8, 1)
    b = RetrievalResult("c2", "d2", "other", "s", 2.0, 1)
    assert keyword_boost("chromadb", a.text) > 0
    assert weighted_fusion("chromadb", [a], [b])[0].chunk_id == "c1"
    assert len(reciprocal_rank_fusion([a], [b])) == 2
