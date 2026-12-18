"""Split documents into retrieval chunks that follow the document's own sections.

Each chunk keeps its heading path ("Expenses and business travel > Hotels and meals"), which is
prepended to the text for search, so a chunk that only says "€130 per night" still matches
"hotel limit". Each chunk is also a list of paragraphs: those become the citation units Claude
points to, so a citation shows one paragraph, not a whole page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loaders import Document

MAX_CHARS = 1200
SEP = " › "


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    audience: str
    paragraphs: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)

    @property
    def heading(self) -> str:
        return f"{self.title}{SEP}{self.section}" if self.section else self.title

    def search_text(self) -> str:
        return f"{self.heading}\n{self.text}"


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def markdown_sections(text: str, title: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if body:
            names = [h for level, h in path if not (level == 1 and h == title)]
            sections.append((SEP.join(names), body))

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, match.group(2).strip()))
        else:
            buf.append(line)
    flush()
    return sections


def _looks_like_heading(line: str, next_line: str | None) -> bool:
    return (
        0 < len(line) <= 60
        and len(line.split()) <= 8
        and line[0].isupper()
        and not line.endswith((".", ",", ":", ";"))
        and next_line is not None
        and len(next_line) > 60
    )


def text_sections(text: str, title: str) -> list[tuple[str, str]]:
    """Sections for text without markup (PDF, .txt): short title-like lines followed by prose are headings.

    PDF extraction breaks paragraphs into visual lines, so lines are re-joined into paragraphs:
    a line that ends a sentence and is clearly shorter than a full line closes the paragraph.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    sections: list[tuple[str, str]] = []
    heading = ""
    paragraphs: list[str] = []
    current: list[str] = []
    width = max((len(ln) for ln in lines), default=80)

    def close_paragraph() -> None:
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    def flush() -> None:
        close_paragraph()
        if paragraphs:
            sections.append((heading, "\n\n".join(paragraphs)))
            paragraphs.clear()

    for i, line in enumerate(lines):
        if not line:
            close_paragraph()
            continue
        next_line = next((ln for ln in lines[i + 1 :] if ln), None)
        if line == title:
            continue
        if _looks_like_heading(line, next_line):
            flush()
            heading = line
            continue
        current.append(line)
        if line.endswith((".", "!", "?")) and len(line) < 0.8 * width:
            close_paragraph()
    flush()
    return sections


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    lines = paragraph.splitlines()
    units = lines if len(lines) > 1 else _SENTENCE_END.split(paragraph)
    joiner = "\n" if len(lines) > 1 else " "
    pieces: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}{joiner}{unit}" if current else unit
        if current and len(candidate) > max_chars:
            pieces.append(current)
            current = unit
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _pack(paragraphs: list[str], max_chars: int) -> list[list[str]]:
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        for piece in _split_long(paragraph, max_chars):
            if current and size + len(piece) > max_chars:
                groups.append(current)
                current, size = [], 0
            current.append(piece)
            size += len(piece)
    if current:
        groups.append(current)
    return groups


def chunk_document(doc: Document, max_chars: int = MAX_CHARS) -> list[Chunk]:
    if doc.kind == "markdown":
        sections = markdown_sections(doc.text, doc.title)
    else:
        sections = text_sections(doc.text, doc.title)

    chunks: list[Chunk] = []
    for section, body in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for group in _pack(paragraphs, max_chars):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=section,
                    audience=doc.audience,
                    paragraphs=tuple(group),
                )
            )
    return chunks
