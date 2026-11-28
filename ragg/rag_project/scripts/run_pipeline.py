from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("query"); parser.add_argument("--method", default="hybrid_weighted")
    args = parser.parse_args()
    print(json.dumps(RAGPipeline().query(args.query, args.method), indent=2, ensure_ascii=False))


if __name__ == "__main__": main()
