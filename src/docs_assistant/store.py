"""SQLite index: documents, chunks and their embeddings. Re-indexing only touches changed files."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_document
from .embeddings import Embedder
from .loaders import Document

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, audience TEXT NOT NULL, owner TEXT NOT NULL,
    updated TEXT NOT NULL, kind TEXT NOT NULL, fingerprint TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord INTEGER NOT NULL, section TEXT NOT NULL, paragraphs TEXT NOT NULL, embedding BLOB NOT NULL
);
"""


@dataclass(frozen=True)
class DocInfo:
    doc_id: str
    title: str
    audience: str
    owner: str
    updated: str
    kind: str


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    chunks_embedded: int = 0

    def summary(self) -> str:
        return (
            f"added {len(self.added)}, updated {len(self.updated)}, removed {len(self.removed)}, "
            f"unchanged {self.unchanged}, chunks embedded {self.chunks_embedded}"
        )


def fingerprint(doc: Document) -> str:
    """Changes when the file or its metadata changes (a PDF's sidecar can change access without touching the PDF)."""
    key = "|".join([doc.sha256, doc.title, doc.audience, doc.owner, doc.updated])
    return hashlib.sha256(key.encode()).hexdigest()


class IndexStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def sync(self, docs: list[Document], embedder: Embedder) -> SyncReport:
        report = SyncReport()
        with self.conn:
            row = self.conn.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
            if row is None or row[0] != embedder.name:
                # Vectors from different models can't be mixed: rebuild everything.
                self.conn.execute("DELETE FROM documents")
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedder', ?)", (embedder.name,)
                )

            existing = dict(self.conn.execute("SELECT doc_id, fingerprint FROM documents"))
            current_ids = {d.doc_id for d in docs}
            changed: list[tuple[Document, list[Chunk]]] = []
            for doc in docs:
                fp = fingerprint(doc)
                if existing.get(doc.doc_id) == fp:
                    report.unchanged += 1
                    continue
                (report.updated if doc.doc_id in existing else report.added).append(doc.doc_id)
                changed.append((doc, chunk_document(doc)))

            for doc_id in sorted(set(existing) - current_ids):
                self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                report.removed.append(doc_id)

            all_chunks = [c for _, chunks in changed for c in chunks]
            vectors = embedder.embed_documents([c.search_text() for c in all_chunks]) if all_chunks else None
            report.chunks_embedded = len(all_chunks)

            offset = 0
            for doc, chunks in changed:
                self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))
                self.conn.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (doc.doc_id, doc.title, doc.audience, doc.owner, doc.updated, doc.kind, fingerprint(doc)),
                )
                for ord_, chunk in enumerate(chunks):
                    assert vectors is not None
                    self.conn.execute(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            chunk.chunk_id,
                            doc.doc_id,
                            ord_,
                            chunk.section,
                            json.dumps(list(chunk.paragraphs)),
                            np.asarray(vectors[offset + ord_], dtype=np.float32).tobytes(),
                        ),
                    )
                offset += len(chunks)
        return report

    def documents(self) -> dict[str, DocInfo]:
        rows = self.conn.execute("SELECT doc_id, title, audience, owner, updated, kind FROM documents")
        return {r[0]: DocInfo(*r) for r in rows}

    def load(self) -> tuple[list[Chunk], np.ndarray]:
        rows = self.conn.execute(
            """SELECT c.chunk_id, c.doc_id, d.title, c.section, d.audience, c.paragraphs, c.embedding
               FROM chunks c JOIN documents d USING (doc_id) ORDER BY c.doc_id, c.ord"""
        ).fetchall()
        chunks = [
            Chunk(chunk_id=r[0], doc_id=r[1], title=r[2], section=r[3], audience=r[4], paragraphs=tuple(json.loads(r[5])))
            for r in rows
        ]
        if not rows:
            return chunks, np.zeros((0, 0), dtype=np.float32)
        matrix = np.stack([np.frombuffer(r[6], dtype=np.float32) for r in rows])
        return chunks, matrix
