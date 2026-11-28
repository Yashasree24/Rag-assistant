from __future__ import annotations

import re


def extract_claims(answer: str) -> list[str]:
    cleaned = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", answer).strip()
    if not cleaned or "do not contain enough information" in cleaned.lower():
        return []
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", cleaned)
    return [s.strip(" -•") for s in sentences if len(s.split()) >= 3]
