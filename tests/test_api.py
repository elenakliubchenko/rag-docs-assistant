from __future__ import annotations

from fastapi.testclient import TestClient

from docs_assistant.app import create_app
from docs_assistant.assistant import Assistant
from docs_assistant.indexing import KnowledgeBase
from docs_assistant.store import DocInfo, SyncReport

from .conftest import FakeClient, citation, response, text_block, tool_use


def make_client(searcher, fake: FakeClient | None = None) -> TestClient:
    documents = {
        c.doc_id: DocInfo(c.doc_id, c.title, c.audience, "", "", "markdown") for c in searcher.chunks
    }
    kb = KnowledgeBase(searcher, documents, SyncReport(), [])

    def factory() -> Assistant:
        if fake is None:
            raise RuntimeError("no credentials")
        return Assistant(fake, searcher, "claude-opus-5-5")

    return TestClient(create_app(kb, factory))


def test_documents_are_filtered_by_role(searcher) -> None:
    client = make_client(searcher)
    employee = {d["doc_id"] for d in client.get("/api/documents", params={"role": "employee"}).json()}
    hr = {d["doc_id"] for d in client.get("/api/documents", params={"role": "hr"}).json()}
    assert "salary-bands.md" not in employee and "salary-bands.md" in hr
    assert client.get("/api/documents", params={"role": "root"}).status_code == 400


def test_search_works_without_the_model(searcher) -> None:
    hits = make_client(searcher).get("/api/search", params={"q": "hotel limit per night", "role": "employee"}).json()
    assert hits[0]["doc_id"] == "expenses-and-travel.md"


def test_ask_returns_parts_and_sources(searcher) -> None:
    fake = FakeClient(
        response("tool_use", tool_use("hotel limit")),
        response("end_turn", text_block("Up to €220 per night.", [citation(0, "| London, Paris, New York, Zurich | €220 |")])),
    )
    res = make_client(searcher, fake).post(
        "/api/ask", json={"session_id": "abcdefgh1234", "role": "employee", "message": "Hotel limit in Paris?"}
    )
    body = res.json()
    assert res.status_code == 200 and body["status"] == "answered"
    assert body["parts"][0] == {"text": "Up to €220 per night.", "sources": [1]}
    assert body["sources"][0]["number"] == 1 and body["searches"] == ["hotel limit"]


def test_model_failure_is_a_clean_502(searcher) -> None:
    res = make_client(searcher).post(
        "/api/ask", json={"session_id": "abcdefgh1234", "role": "employee", "message": "Hi"}
    )
    assert res.status_code == 502 and "Search still works" in res.json()["detail"]


def test_switching_role_starts_a_new_conversation(searcher) -> None:
    fake = FakeClient(response("end_turn", text_block("one")), response("end_turn", text_block("two")))
    client = make_client(searcher, fake)
    client.post("/api/ask", json={"session_id": "abcdefgh1234", "role": "hr", "message": "first"})
    client.post("/api/ask", json={"session_id": "abcdefgh1234", "role": "employee", "message": "second"})
    # The employee's request must not carry the HR conversation.
    assert [m["content"] for m in fake.requests[1]["messages"]] == ["second"]


def test_input_limits(searcher) -> None:
    client = make_client(searcher)
    long = client.post("/api/ask", json={"session_id": "abcdefgh1234", "role": "employee", "message": "x" * 2001})
    assert long.status_code == 422
    assert client.get("/").status_code == 200
