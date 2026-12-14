"""Tests for BFF client SSE parsing and eval-pair building."""

import json

import httpx
from evals.pairs import BffClient, build_eval_pairs

SSE_MEDIA_TYPE = "text/event-stream"


def sse_body(events: list[dict]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def chat_response(events: list[dict]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": SSE_MEDIA_TYPE},
        content=sse_body(events).encode("utf-8"),
    )


def make_bff(events: list[dict], chunks: list[dict]) -> BffClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            return chat_response(events)
        return httpx.Response(200, json={"chunks": chunks, "deps": {"status": "ok"}})

    return BffClient("http://bff-test:8000", transport=httpx.MockTransport(handler))


def test_chat_assembles_deltas_and_citations():
    bff = make_bff(
        events=[
            {"type": "session", "session_id": "s1"},
            {"type": "delta", "text": "Check the "},
            {"type": "delta", "text": "transport path."},
            {"type": "citations", "citations": [{"file_id": "f1", "filename": "a.md"}]},
            {"type": "done", "model": "m", "deps": {"status": "ok"}},
        ],
        chunks=[],
    )
    chat = bff.chat("What first?")
    assert chat["answer"] == "Check the transport path."
    assert chat["citations"] == [{"file_id": "f1", "filename": "a.md"}]
    assert chat["deps"] == {"status": "ok"}


def test_chat_records_degraded_deps_from_done_event():
    bff = make_bff(
        events=[
            {"type": "delta", "text": "fallback"},
            {"type": "done", "model": "m", "deps": {"status": "degraded", "unavailable": ["ogx"]}},
        ],
        chunks=[],
    )
    assert bff.chat("q?")["deps"]["unavailable"] == ["ogx"]


def test_retrieve_returns_context_strings():
    bff = make_bff(
        events=[],
        chunks=[
            {"content": "runbook text", "file_id": "f1"},
            {"content": "", "file_id": "f2"},
        ],
    )
    assert bff.retrieve("query") == ["runbook text"]


def test_request_timeout_env_overrides_default(monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "5")
    bff = make_bff(events=[], chunks=[])
    assert bff._client.timeout == httpx.Timeout(5.0)


def test_request_timeout_defaults_when_env_unset(monkeypatch):
    monkeypatch.delenv("REQUEST_TIMEOUT_SECONDS", raising=False)
    bff = make_bff(events=[], chunks=[])
    assert bff._client.timeout == httpx.Timeout(1800.0)


def test_build_eval_pairs_maps_fixture_fields():
    bff = make_bff(
        events=[{"type": "delta", "text": "answer text"}],
        chunks=[{"content": "context text"}],
    )
    questions = [
        {
            "id": "q1",
            "question": "What is the dampening half-life?",
            "ground_truth": "15 minutes",
            "domain": "ip-transport",
            "unanswerable": False,
        }
    ]
    records = build_eval_pairs(questions, bff)
    assert records == [
        {
            "user_input": "What is the dampening half-life?",
            "response": "answer text",
            "retrieved_contexts": ["context text"],
            "reference": "15 minutes",
        }
    ]
