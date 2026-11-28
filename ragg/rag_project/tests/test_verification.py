from app.schemas import RetrievalResult
from app.verification import CitationVerifier, extract_claims, grounding_metrics


def test_claim_extraction_and_grounding():
    claims = extract_claims("ChromaDB stores vector embeddings. [1] BM25 retrieves exact keywords. [2]")
    assert len(claims) == 2
    evidence = [RetrievalResult("c1", "d1", "ChromaDB stores vector embeddings in a collection.", "s", 1)]
    audits = CitationVerifier(supported_threshold=.6, partial_threshold=.2).verify(claims, evidence)
    metrics = grounding_metrics(audits, 1.0)
    assert audits[0]["status"] == "SUPPORTED"
    assert metrics["total_claims"] == 2
