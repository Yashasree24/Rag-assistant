from __future__ import annotations

import csv
import re
import sys
from pathlib import Path


def normalize_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    paragraphs = [
        re.sub(r"[ \t]+", " ", p).strip()
        for p in re.split(r"\n\s*\n", text)
    ]

    return "\n\n".join(p for p in paragraphs if p)


def read_csv(path: Path) -> list[dict[str, str]]:
    max_int = sys.maxsize

    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int = max_int // 10

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))