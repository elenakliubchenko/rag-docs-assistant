"""Load documents from a folder: Markdown with front matter, plain text and PDF."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .config import AUDIENCES

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Document:
    doc_id: str  # path relative to the docs folder, with forward slashes
    title: str
    audience: str
    owner: str
    updated: str
    kind: str  # "markdown" | "text" | "pdf"
    text: str
    sha256: str


class DocumentError(ValueError):
    pass


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split simple `key: value` front matter from the body. No YAML features needed."""
    if not raw.startswith("---"):
        return {}, raw
    lines = raw.splitlines()
    for end in range(1, len(lines)):
        if lines[end].strip() == "---":
            meta: dict[str, str] = {}
            for line in lines[1:end]:
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip().lower()] = value.strip().strip('"').strip("'")
            return meta, "\n".join(lines[end + 1 :]).lstrip("\n")
    raise DocumentError("front matter is not closed with ---")


def _sidecar_meta(path: Path) -> dict[str, str]:
    """PDFs and text files can't carry front matter, so they may have `<file>.meta.json` next to them."""
    sidecar = path.with_name(path.name + ".meta.json")
    if not sidecar.exists():
        return {}
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    return {str(k).lower(): str(v) for k, v in data.items()}


def _pdf_text(path: Path) -> tuple[str, str | None]:
    reader = PdfReader(path)
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    title = reader.metadata.title if reader.metadata and reader.metadata.title else None
    return "\n\n".join(p for p in pages if p), title


def load_document(path: Path, root: Path) -> Document:
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    doc_id = path.relative_to(root).as_posix()
    suffix = path.suffix.lower()

    if suffix == ".md":
        meta, text = parse_front_matter(raw_bytes.decode("utf-8"))
        kind = "markdown"
        fallback_title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), None)
    elif suffix == ".txt":
        meta, text, kind, fallback_title = _sidecar_meta(path), raw_bytes.decode("utf-8"), "text", None
    elif suffix == ".pdf":
        text, fallback_title = _pdf_text(path)
        meta, kind = _sidecar_meta(path), "pdf"
    else:
        raise DocumentError(f"unsupported file type: {suffix}")

    audience = meta.get("audience", "all")
    if audience not in AUDIENCES:
        raise DocumentError(f"{doc_id}: unknown audience {audience!r}, expected one of {sorted(AUDIENCES)}")
    if not text.strip():
        raise DocumentError(f"{doc_id}: no text could be extracted")

    return Document(
        doc_id=doc_id,
        title=meta.get("title") or fallback_title or path.stem.replace("-", " ").capitalize(),
        audience=audience,
        owner=meta.get("owner", ""),
        updated=meta.get("updated", ""),
        kind=kind,
        text=text,
        sha256=sha,
    )


def load_folder(root: Path) -> tuple[list[Document], list[str]]:
    """Load every supported file under `root`. Returns documents and per-file errors (bad files are skipped)."""
    docs: list[Document] = []
    errors: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        try:
            docs.append(load_document(path, root))
        except Exception as exc:  # one broken file must not stop the whole index
            errors.append(f"{path.relative_to(root).as_posix()}: {exc}")
    return docs, errors
