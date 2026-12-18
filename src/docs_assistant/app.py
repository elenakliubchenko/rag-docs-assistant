"""HTTP API and the demo web page."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import Assistant, Session
from .config import ROLES
from .indexing import KnowledgeBase

log = logging.getLogger("docs_assistant")
STATIC_DIR = Path(__file__).parent / "static"
SESSION_TTL_SECONDS = 30 * 60
MAX_TURNS_PER_SESSION = 30


class AskRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    role: str
    message: str = Field(min_length=1, max_length=2000)


class _SessionEntry:
    def __init__(self, role: str) -> None:
        self.session = Session(role=role)
        self.lock = threading.Lock()
        self.last_used = time.monotonic()


def create_app(kb: KnowledgeBase, assistant_factory: Callable[[], Assistant]) -> FastAPI:
    app = FastAPI(title="Handbook assistant", docs_url=None, redoc_url=None)
    sessions: dict[str, _SessionEntry] = {}
    sessions_lock = threading.Lock()
    assistant_holder: dict[str, Assistant] = {}

    def get_assistant() -> Assistant:
        if "a" not in assistant_holder:
            assistant_holder["a"] = assistant_factory()
        return assistant_holder["a"]

    def check_role(role: str) -> str:
        if role not in ROLES:
            raise HTTPException(400, f"unknown role, use one of: {', '.join(ROLES)}")
        return role

    def session_for(session_id: str, role: str) -> _SessionEntry:
        now = time.monotonic()
        with sessions_lock:
            for key in [k for k, e in sessions.items() if now - e.last_used > SESSION_TTL_SECONDS]:
                del sessions[key]
            entry = sessions.get(session_id)
            # A new role starts a new conversation: earlier answers may quote documents the new role can't read.
            if entry is None or entry.session.role != role:
                entry = sessions[session_id] = _SessionEntry(role)
            entry.last_used = now
            return entry

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "documents": len(kb.documents), "chunks": len(kb.searcher.chunks)}

    @app.get("/api/documents")
    def documents(role: str = Query(...)) -> list[dict[str, str]]:
        allowed = ROLES[check_role(role)]
        return [
            {"doc_id": d.doc_id, "title": d.title, "owner": d.owner, "updated": d.updated, "kind": d.kind}
            for d in sorted(kb.documents.values(), key=lambda d: d.title)
            if d.audience in allowed
        ]

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1, max_length=300), role: str = Query(...), k: int = Query(5, ge=1, le=10)) -> list[dict[str, object]]:
        hits = kb.searcher.search(q, check_role(role), k=k)
        return [
            {
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "section": h.chunk.section,
                "text": h.chunk.text,
                "score": round(h.score, 4),
                "similarity": round(h.dense, 3),
                "bm25": round(h.bm25, 2),
            }
            for h in hits
        ]

    @app.post("/api/ask")
    def ask(body: AskRequest) -> dict[str, object]:
        entry = session_for(body.session_id, check_role(body.role))
        if not entry.lock.acquire(blocking=False):
            raise HTTPException(429, "still answering the previous question")
        try:
            if entry.session.turns >= MAX_TURNS_PER_SESSION:
                raise HTTPException(429, "this conversation is too long, start a new one")
            try:
                assistant = get_assistant()
                answer = assistant.ask(entry.session, body.message.strip())
            except HTTPException:
                raise
            except Exception as exc:
                log.exception("ask failed: %s", type(exc).__name__)
                raise HTTPException(502, "The assistant is not available right now. Search still works.") from exc
            return {
                "status": answer.status,
                "parts": [asdict(p) for p in answer.parts],
                "sources": [asdict(s) for s in answer.sources],
                "searches": answer.searches,
            }
        finally:
            entry.lock.release()

    return app
