from __future__ import annotations

import pytest

from docs_assistant.assistant import MAX_SEARCHES_PER_TURN, SEARCH_TOOL, Assistant, Session

from .conftest import FakeClient, citation, response, text_block, tool_use


def make(searcher, *responses) -> tuple[Assistant, FakeClient]:
    client = FakeClient(*responses)
    return Assistant(client, searcher, model="claude-opus-5-5", effort="low"), client


def test_search_results_go_back_as_citable_search_result_blocks(searcher) -> None:
    assistant, client = make(
        searcher,
        response("tool_use", tool_use("carry over unused days")),
        response("end_turn", text_block("You can carry over up to 5 days.", [citation(0, "You can carry over up to 5 unused days...")])),
    )
    session = Session(role="employee")
    answer = assistant.ask(session, "Can I keep unused holiday?")

    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    blocks = tool_result["content"]
    assert all(b["type"] == "search_result" and b["citations"] == {"enabled": True} for b in blocks)
    assert blocks[0]["source"].startswith("kb://time-off.md#")
    assert blocks[0]["title"].startswith("Time off and holidays › ")

    assert answer.status == "answered"
    assert answer.searches == ["carry over unused days"]
    assert answer.parts[0].sources == [1]
    assert answer.sources[0].doc_id == session.result_chunks[0].doc_id == "time-off.md"


def test_request_shape(searcher) -> None:
    assistant, client = make(searcher, response("end_turn", text_block("I only help with the handbook.")))
    assistant.ask(Session(role="employee"), "Write me a poem")
    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["tools"] == [SEARCH_TOOL] and SEARCH_TOOL["strict"] is True
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert request["output_config"] == {"effort": "low"}
    assert request["fallbacks"] == "default" and request["betas"] == ["server-side-fallback-2026-07-01"]
    assert "tool_choice" not in request


def test_citation_index_counts_results_across_the_whole_conversation(searcher) -> None:
    assistant, _ = make(
        searcher,
        response("tool_use", tool_use("hotel limit")),
        response("end_turn", text_block("Up to €220.", [citation(0, "hotel")])),
        response("tool_use", tool_use("pension")),
        response("end_turn", text_block("4% plus matching.", [citation(5, "pension")])),
    )
    session = Session(role="employee")
    assistant.ask(session, "Hotel limit in Paris?")
    first_batch = len(session.result_chunks)
    assert first_batch == 5
    answer = assistant.ask(session, "And the pension?")
    # Index 5 is the first result of the second search, not of the first one.
    assert answer.sources[0].doc_id == session.result_chunks[5].doc_id == "benefits-overview.pdf"


def test_parallel_searches_are_answered_in_one_message(searcher) -> None:
    assistant, client = make(
        searcher,
        response("tool_use", tool_use("hotel limit", "toolu_a"), tool_use("meal allowance", "toolu_b")),
        response("end_turn", text_block("ok")),
    )
    assistant.ask(Session(role="employee"), "Travel rules?")
    results = client.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]


def test_searches_use_the_session_role(searcher) -> None:
    assistant, client = make(
        searcher,
        response("tool_use", tool_use("salary bands senior engineer Berlin")),
        response("end_turn", text_block("I can't see that.")),
    )
    assistant.ask(Session(role="employee"), "Salary of a senior engineer?")
    blocks = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert not any("salary-bands.md" in b.get("source", "") for b in blocks)


def test_search_limit_per_question(searcher) -> None:
    calls = [response("tool_use", tool_use(f"query {i}", f"toolu_{i}")) for i in range(MAX_SEARCHES_PER_TURN + 1)]
    assistant, client = make(searcher, *calls, response("end_turn", text_block("done")))
    answer = assistant.ask(Session(role="employee"), "?")
    assert len(answer.searches) == MAX_SEARCHES_PER_TURN
    last = client.requests[-1]["messages"][-1]["content"][0]
    assert last["is_error"] is True


def test_failed_call_rolls_back_the_turn(searcher) -> None:
    assistant, _ = make(searcher, response("tool_use", tool_use("hotel")), RuntimeError("network"))
    session = Session(role="employee")
    with pytest.raises(RuntimeError):
        assistant.ask(session, "Hotel?")
    assert session.messages == [] and session.result_chunks == [] and session.turns == 0


def test_refusal_is_rolled_back_and_answered_politely(searcher) -> None:
    assistant, _ = make(searcher, response("refusal", text_block("")))
    session = Session(role="employee")
    answer = assistant.ask(session, "...")
    assert answer.status == "refused" and session.messages == []


def test_endless_tool_loop_gives_up_cleanly(searcher) -> None:
    loop = [response("pause_turn", text_block("")) for _ in range(6)]
    assistant, _ = make(searcher, *loop)
    session = Session(role="employee")
    answer = assistant.ask(session, "?")
    assert answer.status == "gave_up" and session.messages == []
