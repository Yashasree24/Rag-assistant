import pytest

from app.main import QueryRequest
from app.retrieval.semantic import SemanticRetriever
from app.schemas import RetrievalResult


class FakeEmbedder:
    def embed_query(self, query):
        return [0.1, 0.2]


class FakeStore:
    def __init__(self, results):
        self.results = results

    def search(self, embedding, top_k):
        return self.results[:top_k]


def result(chunk_id, score):
    return RetrievalResult(chunk_id, chunk_id, f"Text for {chunk_id}", f"{chunk_id}.pdf", score)


def test_query_request_accepts_multiple_pdf_ids_and_deduplicates():
    request = QueryRequest(query="Compare both", pdf_ids=["pdf-a", "pdf-b", "pdf-a"])

    assert request.selected_pdf_ids() == ["pdf-a", "pdf-b"]


def test_query_request_preserves_legacy_single_pdf_id():
    request = QueryRequest(query="Search one", pdf_id="pdf-a")

    assert request.selected_pdf_ids() == ["pdf-a"]


def test_query_request_rejects_empty_pdf_selection():
    request = QueryRequest(query="Search PDFs", pdf_ids=[])

    with pytest.raises(ValueError, match="at least one"):
        request.selected_pdf_ids()


def test_semantic_retriever_merges_ranked_hits_across_pdf_stores():
    retriever = SemanticRetriever(
        FakeEmbedder(),
        [FakeStore([result("pdf-a-top", 0.9), result("pdf-a-next", 0.6)]),
         FakeStore([result("pdf-b-top", 0.8), result("pdf-b-next", 0.5)])],
    )

    hits = retriever.search("find evidence", top_k=3)

    assert [hit.chunk_id for hit in hits] == ["pdf-a-top", "pdf-b-top", "pdf-a-next"]
    assert [hit.rank for hit in hits] == [1, 2, 3]