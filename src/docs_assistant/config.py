from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Who can read what. A document's `audience` must be one of the values on the right;
# a role sees a document only if the document's audience is in its set.
ROLES: dict[str, frozenset[str]] = {
    "employee": frozenset({"all"}),
    "engineer": frozenset({"all", "engineering"}),
    "manager": frozenset({"all", "managers"}),
    "hr": frozenset({"all", "managers", "hr"}),
}
AUDIENCES: frozenset[str] = frozenset().union(*ROLES.values())


@dataclass(frozen=True)
class Settings:
    docs_dir: Path
    index_path: Path
    claude_model: str
    claude_effort: str
    embedding_model: str
    search_mode: str

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            docs_dir=Path(os.environ.get("DOCS_DIR", PROJECT_ROOT / "docs")),
            index_path=Path(os.environ.get("INDEX_PATH", PROJECT_ROOT / ".index" / "index.sqlite")),
            claude_model=os.environ.get("CLAUDE_MODEL", "claude-opus-5-5"),
            claude_effort=os.environ.get("CLAUDE_EFFORT", "low"),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            search_mode=os.environ.get("SEARCH_MODE", "hybrid"),
        )
