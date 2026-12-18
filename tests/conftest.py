from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from docs_assistant.config import PROJECT_ROOT
from docs_assistant.embeddings import HashingEmbedder
from docs_assistant.loaders import load_folder
from docs_assistant.search import Searcher
from docs_assistant.store import IndexStore

DOCS = PROJECT_ROOT / "docs"


@pytest.fixture(scope="session")
def searcher() -> Searcher:
    docs, errors = load_folder(DOCS)
    assert not errors
    store = IndexStore(":memory:")
    store.sync(docs, HashingEmbedder())
    chunks, matrix = store.load()
    return Searcher(chunks, matrix, HashingEmbedder())


def text_block(text: str, citations: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text, citations=citations)


def tool_use(query: str, id_: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id_, name="search_handbook", input={"query": query})


def citation(index: int, cited_text: str) -> SimpleNamespace:
    return SimpleNamespace(type="search_result_location", search_result_index=index, cited_text=cited_text)


def response(stop_reason: str, *content: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=list(content))


class FakeClient:
    """Plays back scripted responses and records every request, like client.beta.messages.create."""

    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # Snapshot the messages: the assistant keeps appending to the same list.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
