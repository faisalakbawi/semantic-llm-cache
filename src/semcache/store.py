"""SQLite-backed store for cached prompts, embeddings and responses.

Similarity search loads all live rows and computes cosine similarity with
numpy, so a lookup is O(n) in the number of cached entries. That is fine for
the scale of this demo (hundreds to thousands of entries). A production
deployment would swap this for pgvector, FAISS or Qdrant; the store API is
kept small on purpose so the backend can be replaced without touching the
cache logic.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Entry:
    id: int
    prompt: str
    response: str
    embedding: np.ndarray
    created_at: float


class Store:
    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                embedding BLOB NOT NULL,
                model TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def add(self, prompt: str, response: str, embedding: np.ndarray, model: str) -> int:
        cur = self._conn.execute(
            "INSERT INTO entries (prompt, response, embedding, model, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (prompt, response, embedding.astype(np.float32).tobytes(), model, time.time()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def _all_entries(self) -> list[Entry]:
        rows = self._conn.execute(
            "SELECT id, prompt, response, embedding, created_at FROM entries"
        ).fetchall()
        entries = []
        for row_id, prompt, response, blob, created_at in rows:
            vec = np.frombuffer(blob, dtype=np.float32)
            entries.append(Entry(row_id, prompt, response, vec, created_at))
        return entries

    def nearest(
        self, embedding: np.ndarray, ttl_seconds: float | None = None, now: float | None = None
    ) -> tuple[Entry, float] | None:
        """Return (entry, cosine_similarity) for the closest live entry, or None.

        Entries older than ttl_seconds are excluded from the search. Embeddings
        are stored L2-normalized, so cosine similarity is a dot product.
        """
        now = time.time() if now is None else now
        entries = self._all_entries()
        if ttl_seconds is not None:
            entries = [e for e in entries if now - e.created_at <= ttl_seconds]
        if not entries:
            return None
        mat = np.stack([e.embedding for e in entries])
        sims = mat @ embedding
        best = int(np.argmax(sims))
        return entries[best], float(sims[best])

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0])

    def clear(self) -> None:
        self._conn.execute("DELETE FROM entries")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
