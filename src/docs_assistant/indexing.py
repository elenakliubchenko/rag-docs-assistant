from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .embeddings import Embedder, FastEmbedEmbedder
from .loaders import load_folder
from .search import Searcher
from .store import DocInfo, IndexStore, SyncReport


@dataclass
class KnowledgeBase:
    searcher: Searcher
    documents: dict[str, DocInfo]
    report: SyncReport
    errors: list[str]


def build(settings: Settings, embedder: Embedder | None = None) -> KnowledgeBase:
    """Load the docs folder, bring the index up to date (changed files only) and return a searcher."""
    embedder = embedder or FastEmbedEmbedder(settings.embedding_model)
    docs, errors = load_folder(settings.docs_dir)
    store = IndexStore(settings.index_path)
    try:
        report = store.sync(docs, embedder)
        chunks, matrix = store.load()
        documents = store.documents()
    finally:
        store.close()
    if settings.search_mode not in ("hybrid", "bm25", "dense"):
        raise ValueError(f"SEARCH_MODE must be hybrid, bm25 or dense, not {settings.search_mode!r}")
    searcher = Searcher(chunks, matrix, embedder, default_mode=settings.search_mode)  # type: ignore[arg-type]
    return KnowledgeBase(searcher, documents, report, errors)
