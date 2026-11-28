from __future__ import annotations

from app.schemas import RetrievalResult


ABSTENTION = "The provided documents do not contain enough information to answer this question."


def build_context(results: list[RetrievalResult]) -> str:
    return "\n\n".join(
        f"SOURCE [{i}]\nDocument ID: {r.document_id}\nChunk ID: {r.chunk_id}\nSource: {r.source}\nText: {r.text}"
        for i, r in enumerate(results, 1)
    )


def build_prompt(query: str, results: list[RetrievalResult]) -> str:
    return f"""You are a strictly evidence-grounded question answering assistant.
Use only the supplied context. Do not use outside knowledge or invent information.
Cite every factual claim using one or more source markers like [1] or [2].
If the evidence is insufficient, reply exactly: "{ABSTENTION}"
After the answer, do not add a separate source list; the application renders it.

QUESTION:
{query}

CONTEXT:
{build_context(results)}

ANSWER:"""
