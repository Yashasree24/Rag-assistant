from __future__ import annotations

import json
import sqlite3
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (document_id TEXT PRIMARY KEY, source TEXT, text TEXT, metadata TEXT);
CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT, text TEXT, metadata TEXT);
CREATE TABLE IF NOT EXISTS queries (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT DEFAULT CURRENT_TIMESTAMP, query TEXT, retrieval_method TEXT, latency TEXT);
CREATE TABLE IF NOT EXISTS retrieval_results (id INTEGER PRIMARY KEY AUTOINCREMENT, query_id INTEGER, chunk_id TEXT, rank INTEGER, score REAL, stage TEXT);
CREATE TABLE IF NOT EXISTS generated_answers (id INTEGER PRIMARY KEY AUTOINCREMENT, query_id INTEGER, answer TEXT, answerable INTEGER, confidence REAL);
CREATE TABLE IF NOT EXISTS claims (id INTEGER PRIMARY KEY AUTOINCREMENT, query_id INTEGER, claim TEXT, status TEXT, confidence REAL);
CREATE TABLE IF NOT EXISTS citations (id INTEGER PRIMARY KEY AUTOINCREMENT, query_id INTEGER, claim_id INTEGER, chunk_id TEXT, document_id TEXT);
CREATE TABLE IF NOT EXISTS evaluation_results (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT DEFAULT CURRENT_TIMESTAMP, method TEXT, metrics TEXT);
CREATE TABLE IF NOT EXISTS experiments (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT DEFAULT CURRENT_TIMESTAMP, name TEXT, config TEXT, metrics TEXT);
"""


class QueryLogger:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        with self._connect() as connection: connection.executescript(SCHEMA)

    def _connect(self): return sqlite3.connect(self.path)

    def log_documents(self, documents, chunks) -> None:
        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO documents VALUES (?,?,?,?)", [(d.document_id, d.source, d.text, json.dumps(d.metadata)) for d in documents])
            db.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?)", [(c.chunk_id, c.document_id, c.text, json.dumps(c.metadata)) for c in chunks])

    def log_query(self, payload: dict) -> int:
        with self._connect() as db:
            cursor = db.execute("INSERT INTO queries(query,retrieval_method,latency) VALUES (?,?,?)",
                                (payload["query"], payload.get("retrieval_method", "hybrid_weighted"), json.dumps(payload.get("latency", {}))))
            query_id = cursor.lastrowid
            for stage, items in payload.get("retrieval", {}).items():
                db.executemany("INSERT INTO retrieval_results(query_id,chunk_id,rank,score,stage) VALUES (?,?,?,?,?)",
                               [(query_id, x["chunk_id"], x.get("rank"), x.get("score"), stage) for x in items])
            db.execute("INSERT INTO generated_answers(query_id,answer,answerable,confidence) VALUES (?,?,?,?)",
                       (query_id, payload["answer"], int(payload["answerable"]), payload["confidence"]))
            for audit in payload.get("claims", []):
                claim_cursor = db.execute("INSERT INTO claims(query_id,claim,status,confidence) VALUES (?,?,?,?)",
                                          (query_id, audit["claim"], audit["status"], audit["confidence"]))
                if audit.get("evidence_chunk_id"):
                    db.execute("INSERT INTO citations(query_id,claim_id,chunk_id,document_id) VALUES (?,?,?,?)",
                               (query_id, claim_cursor.lastrowid, audit["evidence_chunk_id"], audit["document_id"]))
        return int(query_id)

    def stats(self) -> dict[str, int]:
        with self._connect() as db:
            return {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("documents", "chunks", "queries", "generated_answers", "claims", "citations")}
