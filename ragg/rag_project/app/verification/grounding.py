from __future__ import annotations


def grounding_metrics(audits: list[dict], citation_coverage: float | None = None) -> dict[str, float | int | None]:
    total = len(audits)
    counts = {status: sum(a["status"] == status for a in audits) for status in ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED")}
    return {
        "total_claims": total, "supported_claims": counts["SUPPORTED"],
        "partially_supported_claims": counts["PARTIALLY_SUPPORTED"], "unsupported_claims": counts["UNSUPPORTED"],
        "grounding_score": counts["SUPPORTED"] / total if total else None,
        "partial_support_rate": counts["PARTIALLY_SUPPORTED"] / total if total else None,
        "unsupported_claim_rate": counts["UNSUPPORTED"] / total if total else None,
        "citation_coverage": citation_coverage,
    }
