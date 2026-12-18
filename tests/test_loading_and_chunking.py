from __future__ import annotations

import pytest

from docs_assistant.chunking import chunk_document
from docs_assistant.loaders import DocumentError, load_document, load_folder, parse_front_matter

from .conftest import DOCS, write


def test_front_matter_is_split_from_body() -> None:
    meta, body = parse_front_matter("---\ntitle: Expenses\naudience: all\n---\n\n# Expenses\nText")
    assert meta == {"title": "Expenses", "audience": "all"}
    assert body.startswith("# Expenses")


def test_all_demo_documents_load() -> None:
    docs, errors = load_folder(DOCS)
    assert errors == []
    by_id = {d.doc_id: d for d in docs}
    assert by_id["salary-bands.md"].audience == "hr"
    assert by_id["incident-response.md"].audience == "engineering"
    assert by_id["time-off.md"].title == "Time off and holidays"


def test_pdf_text_and_title_are_extracted() -> None:
    doc = load_document(DOCS / "benefits-overview.pdf", DOCS)
    assert doc.kind == "pdf"
    assert doc.title == "Benefits overview 2027"
    assert "learning budget of €1,200" in doc.text.replace("\n", " ")


def test_pdf_is_split_into_its_sections() -> None:
    doc = load_document(DOCS / "benefits-overview.pdf", DOCS)
    sections = {c.section for c in chunk_document(doc)}
    assert {"Health insurance", "Pension", "Learning budget", "Wellbeing"} <= sections


def test_unknown_audience_is_rejected(tmp_path) -> None:
    path = write(tmp_path / "x.md", "---\naudience: everyone\n---\n# X\nbody")
    with pytest.raises(DocumentError):
        load_document(path, tmp_path)


def test_a_broken_file_does_not_stop_the_folder(tmp_path) -> None:
    write(tmp_path / "good.md", "# Good\nSome text.")
    write(tmp_path / "bad.md", "---\naudience: nobody\n---\ntext")
    docs, errors = load_folder(tmp_path)
    assert [d.doc_id for d in docs] == ["good.md"]
    assert len(errors) == 1 and errors[0].startswith("bad.md")


def test_markdown_chunks_follow_sections_and_keep_heading_path() -> None:
    doc = load_document(DOCS / "expenses-and-travel.md", DOCS)
    chunks = chunk_document(doc)
    hotels = next(c for c in chunks if c.section == "Hotels and meals")
    assert hotels.heading == "Expenses and business travel › Hotels and meals"
    # The table stays one paragraph, so it is cited as a whole.
    assert any(p.startswith("| City |") and "€220" in p for p in hotels.paragraphs)
    assert hotels.search_text().startswith("Expenses and business travel › Hotels and meals\n")


def test_long_sections_are_split_under_the_size_limit(tmp_path) -> None:
    body = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    doc = load_document(write(tmp_path / "long.md", f"# Long\n## Part\n{body}"), tmp_path)
    chunks = chunk_document(doc, max_chars=800)
    assert len(chunks) > 1
    assert all(len(c.text) <= 800 + 2 * len(c.paragraphs) for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"long.md#{i}" for i in range(len(chunks))]


def test_headings_inside_code_blocks_are_not_sections(tmp_path) -> None:
    doc = load_document(write(tmp_path / "c.md", "# C\n## Real\n```\n# not a heading\n```\ntext"), tmp_path)
    assert {c.section for c in chunk_document(doc)} == {"Real"}
