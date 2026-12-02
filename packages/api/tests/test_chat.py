"""Chat endpoint tests: streaming, citations, degradation."""

import asyncio
import json

import respx
from httpx import Response

from tests.conftest import parse_sse

RESPONSES_URL = "http://ogx-test:8321/v1/responses"

OGX_SSE_BODY = "\n".join(
    [
        'data: {"type": "response.output_text.delta", "delta": "Check the "}',
        'data: {"type": "response.output_text.delta", "delta": "BGP flap runbook."}',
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
                                                "file_id": "file-1",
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


@respx.mock
def test_chat_streams_deltas_citations_and_done(client):
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    response = client.post("/api/chat", json={"message": "BGP flap recovery?"})
    assert response.status_code == 200
    events = parse_sse(response.text)

    assert events[0]["type"] == "session"
    assert events[0]["session_id"]
    deltas = [e for e in events if e["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "Check the BGP flap runbook."
    citations = [e for e in events if e["type"] == "citations"]
    assert citations[0]["citations"][0]["file_id"] == "file-1"
    done = events[-1]
    assert done["type"] == "done"
    assert done["model"] == "test-model"
    assert done["deps"] == {"status": "ok"}


@respx.mock
def test_chat_returns_session_history_on_followup(client):
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    first = client.post("/api/chat", json={"message": "first question"})
    session_id = parse_sse(first.text)[0]["session_id"]

    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    client.post("/api/chat", json={"message": "second question", "session_id": session_id})

    sent_body = json.loads(route.calls.last.request.content)
    roles = [m["role"] for m in sent_body["input"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_chat_degrades_when_ogx_unreachable(client):
    # No respx route: httpx attempts a real connection to the unresolvable
    # test host and fails, exercising the transport-error degradation path.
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
    # inside an HTTP-200 SSE stream — the fallback reply must engage
    # instead of an empty answer.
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
    # OGX ends the stream with response.failed when generation fails
    # server-side (e.g. vLLM rejecting a negative token budget after
    # file-search result injection) — the fallback reply must engage
    # instead of an empty answer.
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
    # The BFF must send its own token budget: OGX derives the completion
    # cap as budget minus prompt tokens, so the server-side default goes
    # negative once file-search results inflate the prompt.
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    client.post("/api/chat", json={"message": "budget check"})
    sent_body = json.loads(route.calls.last.request.content)
    assert sent_body["max_output_tokens"] == 32768


@respx.mock
def test_chat_system_prompt_carries_off_topic_refusal_instruction(client):
    # APPENG-7111: without an explicit scope/refusal instruction in the
    # system prompt the model answered off-topic questions (e.g. "best
    # hotel in NYC") from parametric knowledge. Pin that the shipped
    # default prompt tells the model to decline and re-scope.
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=OGX_SSE_BODY))
    client.post("/api/chat", json={"message": "What is the best hotel in NYC?"})
    sent_body = json.loads(route.calls.last.request.content)
    system_message = sent_body["input"][0]
    assert system_message["role"] == "system"
    assert "only operational questions" in system_message["content"]
    assert "outside network operations" in system_message["content"]
    assert "politely decline" in system_message["content"]


async def test_chat_emits_keepalive_pings_during_generation_gaps(monkeypatch):
    # CPU-served models stall for minutes between the session event and the
    # first delta; idle SSE streams are killed by intermediaries (~30s
    # router default, ~60s VPN). The stream must keep emitting pings while
    # the model works, then the real events, with done last.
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

        def create(self):
            session_id = "s1"
            self.history_store[session_id] = []
            return session_id

        def history(self, session_id):
            return self.history_store[session_id]

        def append(self, session_id, message):
            self.history_store[session_id].append(message)

    settings = SimpleNamespace(
        ogx_model="test-model", chat_system_prompt="system", guardrails_enabled=False
    )
    service = ChatService(
        settings=settings, sessions=MemorySessions(), ogx=SlowOgx(), guardrails=None
    )

    events = [event async for event in service.stream_chat_events("BGP flap?", None)]

    event_types = [event["type"] for event in events]
    assert event_types[0] == "session"
    assert event_types.count("ping") >= 2, "no keepalive pings during generation gaps"
    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "Check the BGP flap runbook."
    assert event_types[-1] == "done"
