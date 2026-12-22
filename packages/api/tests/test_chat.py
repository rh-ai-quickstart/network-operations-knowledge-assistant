"""Chat endpoint tests: streaming, citations, degradation."""

import asyncio
import json
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import respx
from httpx import Response

from tests.conftest import parse_sse

RESPONSES_URL = "http://ogx-test:8321/v1/responses"

OGX_SSE_BODY = "\n".join(
    [
        'data: {"type": "response.output_text.delta", "delta": "Check the "}',
        'data: {"type": "response.output_text.delta", "delta": "BGP flap runbook."}',
        'data: {"type": "response.output_text.delta", "delta": "<"}',
        'data: {"type": "response.output_text.delta", "delta": "|5e93c309-5b1a-"}',
        'data: {"type": "response.output_text.delta", "delta": "447d-ac96-13eceb33d5be|>"}',
        'data: {"type": "response.output_text.delta", "delta": " Use metric < 10."}',
        'data: {"type": "response.output_text.delta", "delta": " Keep <|example|>."}',
        "data: [DONE]",
        "data: "
        + json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "annotations": [
                                        {
                                            "type": "file_citation",
                                            "file_citation": {
                                                "file_id": "5e93c309-5b1a-447d-ac96-13eceb33d5be",
                                                "quote": "flap dampening thresholds",
                                            },
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                },
            }
        ),
        "",
    ]
)


@pytest.mark.parametrize("asgi_version", ["2.3", "2.4"])
async def test_chat_disconnect_closes_the_guarded_upstream(monkeypatch, asgi_version):
    from noka_bff.config import Settings
    from noka_bff.routes.chat import chat
    from noka_bff.schemas.chat import ChatRequest
    from noka_bff.services.sessions import SessionStore
    from starlette.requests import ClientDisconnect, Request

    monkeypatch.setattr("noka_bff.services.chat_service.KEEPALIVE_INTERVAL_SECONDS", 0.001)
    ping_sent = asyncio.Event()
    upstream_closed = asyncio.Event()

    async def upstream(messages, *, include_eval_evidence=False, disable_tools=False):
        try:
            yield {"type": "delta", "text": "draft"}
            await asyncio.Future()
        finally:
            upstream_closed.set()

    async def receive():
        await ping_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if b'"type": "ping"' in message.get("body", b""):
            ping_sent.set()
            if asgi_version == "2.4":
                raise OSError("client disconnected")
            await asyncio.Future()

    moderator = SimpleNamespace(
        healthy=AsyncMock(return_value=(True, "")),
        moderate_with_rail=AsyncMock(return_value=("safe input", None)),
    )
    state = SimpleNamespace(
        settings=Settings(guardrails_enabled=True, ogx_model="test-model"),
        sessions=SessionStore(max_sessions=2, max_messages=2),
        ogx=SimpleNamespace(vector_store_ready=AsyncMock(return_value=True), stream_chat=upstream),
        guardrails=moderator,
    )
    scope = {
        "type": "http",
        "asgi": {"spec_version": asgi_version},
        "app": SimpleNamespace(state=state),
    }
    response = await chat(ChatRequest(message="BGP"), Request(scope))
    try:
        await asyncio.wait_for(response(scope, receive, send), timeout=1)
    except ClientDisconnect:
        assert asgi_version == "2.4"

    assert upstream_closed.is_set()
    assert moderator.moderate_with_rail.await_count == 1


@respx.mock
def test_chat_streams_deltas_citations_and_done(client):
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    response = client.post("/api/chat", json={"message": "BGP flap recovery?"})
    assert response.status_code == 200
    events = parse_sse(response.text)

    assert events[0]["type"] == "session"
    assert events[0]["session_id"]
    deltas = [e for e in events if e["type"] == "delta"]
    # The <|uuid|> marker becomes a [1] anchor; plain "<" and the
    # non-uuid "<|example|>" pass through untouched.
    assert "".join(d["text"] for d in deltas) == (
        "Check the BGP flap runbook.[1] Use metric < 10. Keep <|example|>."
    )
    citations = [e for e in events if e["type"] == "citations"]
    assert citations[0]["citations"][0]["file_id"] == "5e93c309-5b1a-447d-ac96-13eceb33d5be"
    done = events[-1]
    assert done["type"] == "done"
    assert done["model"] == "test-model"
    assert done["deps"] == {"status": "ok"}


@respx.mock
def test_chat_numbers_repeated_and_distinct_markers(client):
    # Distinct markers get incrementing anchors; a repeated marker reuses
    # its number.
    body = "\n".join(
        [
            'data: {"type": "response.output_text.delta", "delta": "See '
            "<|5e93c309-5b1a-447d-ac96-13eceb33d5be|> and "
            "<|6f04d419-6c2b-558e-bd97-24fdf44e6ecf|> again "
            "<|5e93c309-5b1a-447d-ac96-13eceb33d5be|>." + '"}',
            "data: [DONE]",
            "",
        ]
    )
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))

    events = parse_sse(client.post("/api/chat", json={"message": "q"}).text)

    deltas = [e for e in events if e["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "See [1] and [2] again [1]."


@respx.mock
def test_chat_citations_carry_scores_and_quotes(client):
    # The request asks OGX to include file_search_call.results; the
    # completed response then enriches citations with the passage score
    # and quote, and orders them to match the [n] anchors (marker file_ids
    # are the cited chunks' ids).
    completed = json.dumps(
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "file_search_call",
                        "results": [
                            {
                                "file_id": "5e93c309-5b1a-447d-ac96-13eceb33d5be",
                                "filename": "ip-transport/bgp-flap-recovery.md",
                                "score": 4.0,
                                "text": "Dampen the flapping peer for 30 minutes.",
                            },
                            {
                                "file_id": "6f04d419-6c2b-558e-bd97-24fdf44e6ecf",
                                "filename": "ran/gnb#chunk-0003-1a2b3c4d.md",
                                "score": 1.5,
                                "text": "cell outage recovery procedure",
                            },
                        ],
                    },
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "annotations": [
                                    {
                                        "type": "file_citation",
                                        "file_citation": {
                                            "file_id": "6f04d419-6c2b-558e-bd97-24fdf44e6ecf"
                                        },
                                    },
                                    {
                                        "type": "file_citation",
                                        "file_citation": {
                                            "file_id": "5e93c309-5b1a-447d-ac96-13eceb33d5be"
                                        },
                                    },
                                ],
                            }
                        ],
                    },
                ]
            },
        }
    )
    body = "\n".join(
        [
            'data: {"type": "response.output_text.delta", "delta": "See '
            "<|5e93c309-5b1a-447d-ac96-13eceb33d5be|> "
            "<|6f04d419-6c2b-558e-bd97-24fdf44e6ecf|>." + '"}',
            "data: [DONE]",
            f"data: {completed}",
            "",
        ]
    )
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))

    events = parse_sse(client.post("/api/chat", json={"message": "q"}).text)

    citations = [e for e in events if e["type"] == "citations"][0]["citations"]
    # 5e93... is cited by the first marker ([1]), so it sorts first and
    # the card numbering matches the inline anchors.
    assert [c["file_id"] for c in citations] == [
        "5e93c309-5b1a-447d-ac96-13eceb33d5be",
        "6f04d419-6c2b-558e-bd97-24fdf44e6ecf",
    ]
    assert citations[0]["quote"] == "Dampen the flapping peer for 30 minutes."
    assert citations[0]["score"] == pytest.approx(1 - math.exp(-4.0))
    assert citations[1]["quote"] == "cell outage recovery procedure"
    assert citations[1]["score"] == pytest.approx(1 - math.exp(-1.5))
    assert citations[1]["filename"] == "ran/gnb.md"


@respx.mock
def test_chat_persists_citations_on_the_assistant_message(client):
    # Citations must survive the session store: a reload (GET
    # /api/sessions/{id}) re-renders them in the UI.
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    response = client.post("/api/chat", json={"message": "BGP flap recovery?"})
    session_id = parse_sse(response.text)[0]["session_id"]

    fetched = client.get(f"/api/sessions/{session_id}")
    assert fetched.status_code == 200
    messages = fetched.json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    # Same citation shape as the live citations event, score and anchor
    # included (None here: the SSE fixture has no file_search_call results
    # and no marker-stamped anchors).
    assert messages[1]["citations"] == [
        {
            "file_id": "5e93c309-5b1a-447d-ac96-13eceb33d5be",
            "filename": None,
            "quote": "flap dampening thresholds",
            "score": None,
            "anchor": 1,
            "anchors": [1],
            "consulted": False,
        }
    ]


@respx.mock
def test_chat_keeps_history_and_allows_followup_without_forced_search(client):
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    first = client.post("/api/chat", json={"message": "How do I check for BGP flaps?"})
    session_id = parse_sse(first.text)[0]["session_id"]
    first_body = json.loads(route.calls.last.request.content)

    message = "Turn that into a bash snippet"
    client.post("/api/chat", json={"message": message, "session_id": session_id})

    sent_body = json.loads(route.calls.last.request.content)
    roles = [m["role"] for m in sent_body["input"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert sent_body["input"][-1]["content"] == message
    assert first_body["tool_choice"] == {"type": "file_search"}
    assert sent_body["tool_choice"] == "auto"
    assert sent_body["tools"] == first_body["tools"]
    assert "Use file search for new facts" in sent_body["input"][0]["content"]


def test_chat_degrades_when_ogx_unreachable(client):
    # No respx route: httpx fails on the unresolvable test host, exercising
    # the transport-error degradation path.
    response = client.post("/api/chat", json={"message": "anything"})
    assert response.status_code == 200
    events = parse_sse(response.text)

    done = events[-1]
    assert done["type"] == "done"
    assert done["model"] is None
    assert done["deps"]["status"] == "degraded"
    assert "ogx" in done["deps"]["unavailable"]
    assert "unavailable" in parse_sse(response.text)[1]["text"]


@respx.mock
def test_chat_degrades_when_model_unconfigured(client):
    import noka_bff
    from fastapi.testclient import TestClient

    app = noka_bff.create_app()
    app.state.settings.ogx_model = ""
    with TestClient(app) as unconfigured_client:
        respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
        response = unconfigured_client.post("/api/chat", json={"message": "hi"})
        events = parse_sse(response.text)
        assert events[-1]["deps"] == {"status": "degraded", "unavailable": ["model"]}


@respx.mock
def test_chat_degrades_when_ogx_streams_error_event(client):
    # OGX reports request-level failures (unknown model) as error events
    # inside an HTTP-200 SSE stream.
    body = "\n".join(
        [
            'data: {"type": "response.created"}',
            'data: {"type": "error", "code": "404", "message": "Model \'x\' not found."}',
            "",
        ]
    )
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    response = client.post("/api/chat", json={"message": "anything"})

    events = parse_sse(response.text)
    done = events[-1]
    assert done["type"] == "done"
    assert done["model"] is None
    assert done["deps"]["status"] == "degraded"
    assert "ogx" in done["deps"]["unavailable"]
    assert "unavailable" in events[1]["text"]


@respx.mock
def test_chat_degrades_when_ogx_streams_response_failed(client):
    # OGX ends the stream with response.failed on server-side generation
    # failure.
    body = "\n".join(
        [
            'data: {"type": "response.created"}',
            'data: {"type": "response.failed", "response": {"status": "failed", '
            '"error": {"code": "invalid_request_error", '
            '"message": "max_tokens must be at least 1, got -3608"}}}',
            "",
        ]
    )
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    response = client.post("/api/chat", json={"message": "anything"})

    events = parse_sse(response.text)
    done = events[-1]
    assert done["type"] == "done"
    assert done["model"] is None
    assert done["deps"]["status"] == "degraded"
    assert "ogx" in done["deps"]["unavailable"]
    assert "unavailable" in events[1]["text"]


@respx.mock
def test_chat_request_sends_explicit_max_output_tokens(client):
    # OGX derives the completion cap as budget minus prompt tokens, so the
    # server-side default goes negative once file-search results inflate
    # the prompt.
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    client.post("/api/chat", json={"message": "budget check"})
    sent_body = json.loads(route.calls.last.request.content)
    assert sent_body["max_output_tokens"] == 32768


@respx.mock
def test_chat_request_includes_file_search_results(client):
    # Without the include flag the completed response carries only bare
    # annotations — no passage scores, usually no quotes.
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    client.post("/api/chat", json={"message": "citation check"})
    sent_body = json.loads(route.calls.last.request.content)
    assert sent_body["include"] == ["file_search_call.results"]


@respx.mock
def test_chat_system_prompt_carries_runbook_scoping_and_knowledge_instructions(client):
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    client.post("/api/chat", json={"message": "What is the best hotel in NYC?"})
    sent_body = json.loads(route.calls.last.request.content)
    system_message = sent_body["input"][0]
    assert system_message["role"] == "system"
    content = system_message["content"]
    # Runbook grounding applies only when the runbooks cover what is asked.
    assert "When the retrieved runbooks cover what is asked" in content
    # Everything else is answered from the model's own knowledge, without
    # refusing or disclaiming missing runbook coverage.
    assert "answer helpfully from your own standard knowledge without refusing" in content
    # This-network specifics missing from the runbooks still get the plain
    # absence statement, not a guess.
    assert "say so plainly instead of guessing" in content


@respx.mock
def test_chat_system_prompt_carries_procedure_and_multi_incident_instructions(client):
    # Single-runbook answers keep the full procedure (thresholds, timing,
    # observation windows); multi-incident questions get one section per
    # incident with per-part citations — without this the tuned model
    # answers only the first incident (2026-12-16 multi-hop regression).
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    client.post("/api/chat", json={"message": "AMF storm and LSP congestion at once?"})
    content = json.loads(route.calls.last.request.content)["input"][0]["content"]
    assert "Follow the runbook's full procedure" in content
    assert "numeric thresholds, timing rules, and observation windows" in content
    assert "handle each incident in its own section" in content
    assert "search the runbooks separately for each incident" in content


async def test_chat_emits_keepalive_pings_during_generation_gaps(monkeypatch):
    # Idle SSE streams get killed by intermediaries (~30s router default,
    # ~60s VPN); pings must keep flowing while the model works.
    from types import SimpleNamespace

    import noka_bff.services.chat_service as chat_service_module
    from noka_bff.services.chat_service import ChatService

    monkeypatch.setattr(chat_service_module, "KEEPALIVE_INTERVAL_SECONDS", 0.05)

    class SlowOgx:
        async def vector_store_ready(self):
            return True

        async def stream_chat(self, messages):
            await asyncio.sleep(0.2)  # generation gap: several keepalive intervals
            yield {"type": "delta", "text": "Check the "}
            await asyncio.sleep(0.2)
            yield {"type": "delta", "text": "BGP flap runbook."}

    class MemorySessions:
        def __init__(self):
            self.history_store = {}

        def create(self, owner):
            session_id = "s1"
            self.history_store[session_id] = []
            return session_id

        def exists(self, owner, session_id):
            return session_id in self.history_store

        def history(self, owner, session_id):
            return self.history_store[session_id]

        def append(self, owner, session_id, message):
            self.history_store[session_id].append(message)

    settings = SimpleNamespace(
        ogx_model="test-model", chat_system_prompt="system", guardrails_enabled=False
    )
    service = ChatService(
        settings=settings, sessions=MemorySessions(), ogx=SlowOgx(), guardrails=None, owner="user"
    )

    events = [event async for event in service.stream_chat_events("BGP flap?", None)]

    event_types = [event["type"] for event in events]
    assert event_types[0] == "session"
    assert event_types.count("ping") >= 2, "no keepalive pings during generation gaps"
    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "Check the BGP flap runbook."
    assert event_types[-1] == "done"


# ─── Retrieval gate (MIN_RELEVANCE) ────────────────────────────────────────
# Calibrated 2026-12-16 against the live corpus: off-corpus questions top
# out around 0.66 normalized, answerable ones score 0.85+. The gate only
# solves the off-corpus class; topical-but-uncovered questions (fiber-cut
# SLA at 0.856) pass any sane threshold and need claim grounding instead.

GATE_SEARCH_URL = "http://ogx-test:8321/v1/vector_stores/vs-test/search"


def _gate_search_body(raw_score: float) -> dict:
    return {
        "data": [
            {
                "file_id": "file-gate",
                "filename": "runbook-gate.md",
                "score": raw_score,
                "content": [{"type": "text", "text": "semi-related runbook text"}],
            }
        ]
    }


@pytest.fixture()
def gate_client():
    """App with the pre-generation retrieval gate armed at MIN_RELEVANCE=0.75."""
    from unittest.mock import patch

    from fastapi.testclient import TestClient
    from noka_bff import create_app

    from tests.conftest import TEST_ENVIRONMENT

    with patch.dict("os.environ", {**TEST_ENVIRONMENT, "MIN_RELEVANCE": "0.75"}):
        app = create_app()
        with TestClient(app) as test_client:
            yield test_client


def _assert_not_documented_reply(events: list[dict]) -> None:
    from noka_bff.services.chat_service import NOT_DOCUMENTED_REPLY

    deltas = [event for event in events if event["type"] == "delta"]
    assert len(deltas) == 1
    assert deltas[0]["text"] == NOT_DOCUMENTED_REPLY
    done = events[-1]
    assert done["type"] == "done"
    assert done["deps"] == {"status": "ok"}


@respx.mock
def test_chat_gate_blocks_question_with_no_corpus_coverage(gate_client):
    # Off-corpus retrieval: raw BM25 1.1 squashes to 0.667, below the 0.75
    # floor, so the gate answers "not documented" and never calls the model.
    responses_route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    respx.post(GATE_SEARCH_URL).mock(return_value=Response(200, json=_gate_search_body(1.1)))

    response = gate_client.post("/api/chat", json={"message": "What is the capital of France?"})

    events = parse_sse(response.text)
    assert not responses_route.called
    _assert_not_documented_reply(events)


@respx.mock
def test_chat_gate_blocks_when_retrieval_returns_nothing(gate_client):
    # An empty search result is zero coverage: same not-documented reply.
    responses_route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    respx.post(GATE_SEARCH_URL).mock(
        return_value=Response(200, json={"data": [], "has_more": False})
    )

    response = gate_client.post("/api/chat", json={"message": "irrelevant query"})
    events = parse_sse(response.text)
    assert not responses_route.called
    _assert_not_documented_reply(events)


@respx.mock
def test_chat_gate_passes_strong_retrieval_to_the_model(gate_client):
    # Top chunk at raw 4.0 (0.98 normalized) clears the floor and the model
    # generates normally.
    respx.post(GATE_SEARCH_URL).mock(return_value=Response(200, json=_gate_search_body(4.0)))
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))

    events = parse_sse(gate_client.post("/api/chat", json={"message": "BGP flap recovery?"}).text)

    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == (
        "Check the BGP flap runbook.[1] Use metric < 10. Keep <|example|>."
    )


@respx.mock
def test_chat_gate_fails_open_when_search_is_unavailable(gate_client):
    # A search outage must not block chat: the gate skips and the model
    # answers as usual.
    respx.post(GATE_SEARCH_URL).mock(return_value=Response(500))
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))

    events = parse_sse(gate_client.post("/api/chat", json={"message": "BGP flap recovery?"}).text)

    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == (
        "Check the BGP flap runbook.[1] Use metric < 10. Keep <|example|>."
    )


@respx.mock
def test_chat_gate_is_off_without_min_relevance(client):
    # Default config makes no pre-generation search call at all.
    search_route = respx.post(GATE_SEARCH_URL).mock(
        return_value=Response(200, json=_gate_search_body(1.1))
    )
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))

    events = parse_sse(client.post("/api/chat", json={"message": "BGP flap recovery?"}).text)

    assert not search_route.called
    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == (
        "Check the BGP flap runbook.[1] Use metric < 10. Keep <|example|>."
    )
