from __future__ import annotations

import re
from collections import Counter


def _tokens(text: str) -> list[str]: return re.findall(r"\w+", text.lower())


def exact_match(prediction: str, truth: str) -> float:
    return float(" ".join(_tokens(prediction)) == " ".join(_tokens(truth)))


def token_f1(prediction: str, truth: str) -> float:
    p, t = Counter(_tokens(prediction)), Counter(_tokens(truth))
    overlap = sum((p & t).values())
    if not p or not t: return float(p == t)
    precision, recall = overlap / sum(p.values()), overlap / sum(t.values())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
