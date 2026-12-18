"""SQLite store: documents, chunks, BM25 (FTS5), vectors, and the audit log.

Every search takes the *set of document IDs the user may see* and restricts the query to it, so
unauthorised text is never retrieved, scored, or sent to the LLM. Vectors are scanned with numpy,
which is fine for a few hundred thousand chunks; for larger corpora swap this class for a
Postgres/pgvector implementation with the same method signatures.
"""

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from legal_rag.models import ChunkRecord, DocMeta, User
from legal_rag.security import can_access

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, title TEXT, source_path TEXT, doc_type TEXT,
  matter_id TEXT, client_id TEXT, visibility TEXT, walled_users TEXT, ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ord INTEGER, page INTEGER,
  section TEXT, text TEXT, embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  chunk_id UNINDEXED, text, section, tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, user_id TEXT, action TEXT, detail TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


# Filler words that add noise to keyword matching. Deliberately short: legal terms such as
# "shall", "may", "not" and "party" are meaningful and are kept.
STOPWORDS = frozenset(
    "a an and are as at be by do does for from has have how i if in is it its of on or our s "
    "that the their there these this to was were what when where which who whose will with".split()
)


class NotFound(Exception):
    """Raised for a missing document *or* one the user may not see (so existence never leaks)."""


class Store:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    # ---------- embedding signature ----------
    def check_embedder(self, name: str, dim: int) -> None:
        sig = f"{name}:{dim}"
        with self.lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
            if row is None:
                self.conn.execute("INSERT INTO meta VALUES ('embedder', ?)", (sig,))
                self.conn.commit()
            elif row["value"] != sig:
                raise RuntimeError(
                    f"This database was built with embedder '{row['value']}' but you are using "
                    f"'{sig}'. Re-ingest into a fresh DB_PATH, or switch EMBED_BACKEND back."
                )

    # ---------- documents ----------
    def has_document(self, doc_id: str) -> bool:
        with self.lock:
            return self.conn.execute(
                "SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)
            ).fetchone() is not None

    def add_document(self, meta: DocMeta, chunks: list[ChunkRecord], vectors: np.ndarray) -> None:
        meta = meta.model_copy(update={"ingested_at": datetime.now(UTC).isoformat()})
        with self.lock:
            self.conn.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
                (meta.doc_id, meta.title, meta.source_path, meta.doc_type, meta.matter_id,
                 meta.client_id, meta.visibility, json.dumps(meta.walled_users), meta.ingested_at),
            )
            for chunk, vec in zip(chunks, vectors, strict=True):
                self.conn.execute(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
                    (chunk.chunk_id, chunk.doc_id, chunk.ord, chunk.page, chunk.section,
                     chunk.text, vec.astype(np.float32).tobytes()),
                )
                self.conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, text, section) VALUES (?,?,?)",
                    (chunk.chunk_id, chunk.text, chunk.section),
                )
            self.conn.commit()

    def delete_document(self, doc_id: str) -> None:
        with self.lock:
            ids = [r["chunk_id"] for r in self.conn.execute(
                "SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]
            for cid in ids:
                self.conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (cid,))
            self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            self.conn.commit()

    def delete_matter(self, matter_id: str) -> int:
        with self.lock:
            ids = [r["doc_id"] for r in self.conn.execute(
                "SELECT doc_id FROM documents WHERE matter_id=?", (matter_id,))]
        for doc_id in ids:
            self.delete_document(doc_id)
        return len(ids)

    @staticmethod
    def _meta(row: sqlite3.Row) -> DocMeta:
        return DocMeta(
            doc_id=row["doc_id"], title=row["title"], source_path=row["source_path"] or "",
            doc_type=row["doc_type"], matter_id=row["matter_id"], client_id=row["client_id"],
            visibility=row["visibility"], walled_users=json.loads(row["walled_users"] or "[]"),
            ingested_at=row["ingested_at"] or "",
        )

    def list_documents(self, user: User) -> list[DocMeta]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM documents ORDER BY title").fetchall()
        return [m for m in (self._meta(r) for r in rows) if can_access(user, m)]

    def get_document(self, user: User, doc_id: str) -> DocMeta:
        with self.lock:
            row = self.conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if row is None or not can_access(user, self._meta(row)):
            raise NotFound(doc_id)
        return self._meta(row)

    def allowed_doc_ids(
        self, user: User, doc_type: str | None = None, matter_id: str | None = None
    ) -> list[str]:
        """The permission filter. Runs BEFORE any retrieval."""
        out = []
        for meta in self.list_documents(user):
            if doc_type and meta.doc_type != doc_type:
                continue
            if matter_id and meta.matter_id != matter_id:
                continue
            out.append(meta.doc_id)
        return out

    # ---------- chunks ----------
    @staticmethod
    def _chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"], doc_id=row["doc_id"], ord=row["ord"], page=row["page"],
            section=row["section"] or "", text=row["text"],
        )

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM chunks WHERE chunk_id IN (SELECT value FROM json_each(?))",
                (json.dumps(chunk_ids),),
            ).fetchall()
        return {r["chunk_id"]: self._chunk(r) for r in rows}

    def doc_chunks(self, doc_id: str) -> list[ChunkRecord]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM chunks WHERE doc_id=? ORDER BY ord", (doc_id,)
            ).fetchall()
        return [self._chunk(r) for r in rows]

    # ---------- search (always scoped to allowed doc IDs) ----------
    def bm25_search(self, query: str, doc_ids: list[str], k: int) -> list[tuple[str, float]]:
        import re

        words = re.findall(r"[A-Za-z0-9]+", query)
        terms = [w for w in words if w.lower() not in STOPWORDS] or words
        if not terms or not doc_ids:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        with self.lock:
            rows = self.conn.execute(
                """SELECT c.chunk_id AS chunk_id, bm25(chunks_fts) AS s
                   FROM chunks_fts JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                   WHERE chunks_fts MATCH ? AND c.doc_id IN (SELECT value FROM json_each(?))
                   ORDER BY s LIMIT ?""",
                (match, json.dumps(doc_ids), k),
            ).fetchall()
        return [(r["chunk_id"], -float(r["s"])) for r in rows]

    def vector_search(self, qvec: np.ndarray, doc_ids: list[str], k: int) -> list[tuple[str, float]]:
        if not doc_ids:
            return []
        with self.lock:
            rows = self.conn.execute(
                "SELECT chunk_id, embedding FROM chunks "
                "WHERE doc_id IN (SELECT value FROM json_each(?))",
                (json.dumps(doc_ids),),
            ).fetchall()
        if not rows:
            return []
        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        scores = matrix @ qvec.astype(np.float32)
        order = np.argsort(-scores)[:k]
        return [(rows[i]["chunk_id"], float(scores[i])) for i in order]

    # ---------- audit log (append-only by convention: no update/delete methods exist) ----------
    def log_audit(self, user_id: str, action: str, detail: dict, status: str) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT INTO audit (ts, user_id, action, detail, status) VALUES (?,?,?,?,?)",
                (datetime.now(UTC).isoformat(), user_id, action, json.dumps(detail), status),
            )
            self.conn.commit()

    def read_audit(self, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]
