from __future__ import annotations

import pytest

from docs_assistant.embeddings import HashingEmbedder
from docs_assistant.loaders import load_folder
from docs_assistant.search import BM25, tokenize
from docs_assistant.store import IndexStore

from .conftest import write


def test_tokenize_drops_stopwords_and_light_stems() -> None:
    assert tokenize("How many days are carried over?") == ["day", "carri", "over"]
    assert tokenize("booking bookings") == ["book", "booking"]


def test_bm25_prefers_documents_with_rare_query_terms() -> None:
    bm = BM25([["hotel", "limit", "paris"], ["laptop", "replacement"], ["hotel", "breakfast"]])
    import numpy as np

    scores = bm.scores(["hotel", "paris"], np.arange(3))
    assert scores.argmax() == 0 and scores[1] == 0


@pytest.mark.parametrize(
    ("query", "doc_id"),
    [
        ("carry over unused days", "time-off.md"),
        ("hotel limit per night", "expenses-and-travel.md"),
        ("lost laptop report", "security-policy.md"),
        ("pension contribution", "benefits-overview.pdf"),
    ],
)
def test_hybrid_search_finds_the_right_document(searcher, query, doc_id) -> None:
    hits = searcher.search(query, "employee", k=3)
    assert hits and hits[0].chunk.doc_id == doc_id


def test_roles_only_search_documents_they_can_read(searcher) -> None:
    query = "salary range senior engineer Berlin"
    employee_docs = {h.chunk.doc_id for h in searcher.search(query, "employee", k=10)}
    manager_docs = {h.chunk.doc_id for h in searcher.search(query, "manager", k=10)}
    hr_docs = {h.chunk.doc_id for h in searcher.search(query, "hr", k=10)}
    assert "salary-bands.md" not in employee_docs | manager_docs
    assert "salary-bands.md" in hr_docs
    assert all(searcher.chunks[i].audience == "all" for i in searcher.visible("employee"))


def test_engineering_docs_are_hidden_from_other_roles(searcher) -> None:
    for mode in ("hybrid", "bm25", "dense"):
        hits = searcher.search("SEV1 incident postmortem on-call", "employee", k=10, mode=mode)
        assert all(h.chunk.audience == "all" for h in hits)


def test_unknown_role_is_an_error(searcher) -> None:
    with pytest.raises(ValueError):
        searcher.search("anything", "admin")


def test_unrelated_question_returns_nothing(searcher) -> None:
    assert searcher.search("zebra quantum guitar", "employee") == []


def test_reindex_only_embeds_changed_files(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    write(docs_dir / "a.md", "# A\n## One\nAlpha policy text.")
    write(docs_dir / "b.md", "# B\n## Two\nBeta policy text.")
    store = IndexStore(tmp_path / "index.sqlite")
    embedder = HashingEmbedder()

    first = store.sync(load_folder(docs_dir)[0], embedder)
    assert sorted(first.added) == ["a.md", "b.md"] and first.chunks_embedded == 2

    second = store.sync(load_folder(docs_dir)[0], embedder)
    assert second.unchanged == 2 and second.chunks_embedded == 0

    write(docs_dir / "a.md", "# A\n## One\nAlpha policy text, changed.")
    (docs_dir / "b.md").unlink()
    third = store.sync(load_folder(docs_dir)[0], embedder)
    assert third.updated == ["a.md"] and third.removed == ["b.md"] and third.chunks_embedded == 1

    chunks, matrix = store.load()
    assert [c.doc_id for c in chunks] == ["a.md"] and matrix.shape == (1, embedder.dim)
    assert "changed" in chunks[0].text


def test_access_change_without_content_change_is_reindexed(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    write(docs_dir / "a.md", "---\naudience: all\n---\n# A\nText.")
    store = IndexStore(tmp_path / "index.sqlite")
    store.sync(load_folder(docs_dir)[0], HashingEmbedder())
    write(docs_dir / "a.md", "---\naudience: hr\n---\n# A\nText.")
    report = store.sync(load_folder(docs_dir)[0], HashingEmbedder())
    assert report.updated == ["a.md"]
    assert store.load()[0][0].audience == "hr"


def test_changing_the_embedding_model_rebuilds_the_index(tmp_path) -> None:
    docs_dir = tmp_path / "docs"
    write(docs_dir / "a.md", "# A\nText.")
    store = IndexStore(tmp_path / "index.sqlite")
    store.sync(load_folder(docs_dir)[0], HashingEmbedder(dim=64))
    report = store.sync(load_folder(docs_dir)[0], HashingEmbedder(dim=128))
    assert report.added == ["a.md"] and report.chunks_embedded == 1
    assert store.load()[1].shape == (1, 128)
