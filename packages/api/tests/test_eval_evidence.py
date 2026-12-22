"""The private evaluator receives only approved same-request passages."""

import json
import math
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient, Response
from noka_bff import create_app
from noka_bff.config import Settings
from noka_bff.routes.chat import EVAL_REQUEST_HEADER
from noka_bff.services.chat_service import (
    BLOCKED_REPLY,
    FALLBACK_REPLY,
    OFF_TOPIC_RAIL,
    OFF_TOPIC_REPLY,
    REFUSAL_REPLY,
    ChatService,
)
from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT
from respx import mock

from tests.conftest import parse_sse

OGX_URL = "http://eval-ogx:8321"
PASSAGE = "Hotel configuration recipe. Contact editor@3gpp.org."
REDACTED_PASSAGE = "Hotel configuration recipe. Contact [REDACTED]."
ANSWER = "Check the BGP peer."
CITED_FILE_ID = "5e93c309-5b1a-447d-ac96-13eceb33d5be"


def _ogx_completion(
    results: list[dict] | None, *, stream_text: bool = True, content: list[dict] | None = None
) -> str:
    events = [{"type": "response.output_text.delta", "delta": ANSWER}] if stream_text else []
    events.append(
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {"type": "file_search_call", "status": "completed", "results": results},
                    {"type": "message", "role": "assistant", "content": content or []},
                ],
            },
        }
    )
    return "\n".join(f"data: {json.dumps(event)}" for event in events)


def _ogx_incomplete(reason: str = "max_output_tokens") -> str:
    """A response the server deliberately ends without an answer (budget /
    length / iteration cut, or a truncated tool-call stream returned to the
    client)."""
    events = [
        {
            "type": "response.incomplete",
            "response": {"status": "incomplete", "incomplete_reason": reason},
        }
    ]
    return "\n".join(f"data: {json.dumps(event)}" for event in events)


def _ogx_response_failed() -> str:
    """The stream OGX emits when its tool executor crashes on an
    empty-argument tool call (APPENG-7375): a JSON decode error surfaces as
    response.failed."""
    events = [
        {"type": "response.created"},
        {
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {
                    "code": "server_error",
                    "message": "Expecting value: line 1 column 1 (char 0)",
                },
            },
        },
    ]
    return "\n".join(f"data: {json.dumps(event)}" for event in events)


def _ogx_cited_completion() -> str:
    """A completed stream that answers with an inline cited passage."""
    events = [
        {
            "type": "response.output_text.delta",
            "delta": f"Check the BGP peer <|{CITED_FILE_ID}|>.",
        },
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "file_search_call",
                        "status": "completed",
                        "results": [
                            {
                                "file_id": CITED_FILE_ID,
                                "filename": "ip-transport/bgp-flap-recovery.md",
                                "score": 4.0,
                                "text": PASSAGE,
                            }
                        ],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": ANSWER}],
                    },
                ],
            },
        },
    ]
    return "\n".join(f"data: {json.dumps(event)}" for event in events)


@mock
async def test_eval_evidence_uses_completed_response_and_private_opt_in():
    upstream = mock.post(f"{OGX_URL}/v1/responses")
    unapproved_draft = "Unmoderated draft."
    failed_stream = "\n".join(
        f"data: {json.dumps(event)}"
        for event in (
            {"type": "response.output_text.delta", "delta": unapproved_draft},
            {"type": "response.failed"},
        )
    )
    completion = _ogx_completion([{"text": PASSAGE}])
    upstream.mock(
        side_effect=[
            Response(200, text=failed_stream),
            Response(200, text=completion),
            Response(200, text=completion),
        ]
    )
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_text = AsyncMock(side_effect=AssertionError("input rail called on output"))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    request_id = str(uuid4())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            eval_response = await client.post(
                "/api/chat",
                json={"message": "BGP incident"},
                headers={EVAL_REQUEST_HEADER: request_id},
            )
            normal_response = await client.post("/api/chat", json={"message": "BGP incident"})
    assert eval_response.status_code == normal_response.status_code == 200
    assert upstream.call_count == 3
    assert unapproved_draft not in eval_response.text
    for call in upstream.calls:
        body = json.loads(call.request.content)
        assert body["tool_choice"] == {"type": "file_search"}
        assert body["max_tool_calls"] == 1
    events = parse_sse(eval_response.text)
    assert events[-2] == {
        "type": "eval_evidence",
        "request_id": request_id,
        "retrieved_contexts": [REDACTED_PASSAGE],
    }
    assert events[-1]["request_id"] == request_id
    assert events[-1]["eval_status"] == "ok"
    assert "editor@3gpp.org" not in eval_response.text
    assert REDACTED_PASSAGE not in normal_response.text
    assert moderation.moderate_with_rail.await_count == 2
    moderation.moderate_text.assert_not_awaited()


@pytest.mark.parametrize(
    "part", [{"type": "output_text", "text": ANSWER}, {"type": "refusal", "refusal": ANSWER}, None]
)
@mock
async def test_guarded_completion_only_output_is_published_if_present(part):
    completion = _ogx_completion(
        [{"text": PASSAGE}], stream_text=False, content=[part] if part else []
    )
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        return_value=Response(200, text=completion)
    )
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_text = AsyncMock(side_effect=AssertionError("input rail called on output"))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post(
                "/api/chat", json={"message": "BGP"}, headers={EVAL_REQUEST_HEADER: str(uuid4())}
            )

    events = parse_sse(reply.text)
    assert upstream.call_count == (1 if part else 2)
    assert events[-1]["eval_status"] == ("ok" if part else "policy_refusal")
    assert (ANSWER in reply.text) is bool(part)
    moderation.moderate_text.assert_not_awaited()
    if not part:
        # A refusal-shaped completion publishes the standard refusal reply,
        # keeps the retrieval evidence (the rag-up probe proves stack
        # readiness from it), and records policy_refusal so the quality gate
        # scores the outcome.
        assert REFUSAL_REPLY in reply.text
        evidence_events = [e for e in events if e["type"] == "eval_evidence"]
        assert len(evidence_events) == 1
        assert REDACTED_PASSAGE in evidence_events[0]["retrieved_contexts"][0]
    else:
        assert REFUSAL_REPLY not in reply.text


@mock
async def test_incomplete_response_scores_as_a_refusal_for_evaluation():
    """The server ending the response incomplete (spend-class cut) is a
    scored no-answer outcome for evaluation — not a dependency failure: the
    leg completes and the quality gate judges the candidate."""
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        return_value=Response(200, text=_ogx_incomplete())
    )
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post(
                "/api/chat", json={"message": "BGP"}, headers={EVAL_REQUEST_HEADER: str(uuid4())}
            )

    events = parse_sse(reply.text)
    assert upstream.call_count == 2  # one retry, then the refusal is recorded
    assert events[-1]["eval_status"] == "policy_refusal"
    assert events[-1]["deps"]["status"] == "ok"
    assert REFUSAL_REPLY in reply.text


@mock
async def test_incomplete_response_degrades_production_chat():
    """Without an evaluation header the same incomplete response retries
    once and then degrades — production never publishes a silent refusal."""
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        return_value=Response(200, text=_ogx_incomplete())
    )
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    done = events[-1]
    assert done["deps"]["status"] == "degraded"
    assert "eval_status" not in done
    from noka_bff.services.chat_service import FALLBACK_REPLY

    assert FALLBACK_REPLY in reply.text


@pytest.mark.parametrize(
    "empty_first_stream",
    [
        pytest.param(_ogx_incomplete(), id="ramble-to-token-cap"),
        pytest.param(
            _ogx_completion([], stream_text=False, content=[]), id="completed-without-answer"
        ),
    ],
)
@mock
async def test_empty_first_stream_retries_once_and_serves_answer_with_citations(
    empty_first_stream, caplog
):
    """The no-visible-answer class retries the full request once; the fresh
    sample answers with citations instead of degrading to FALLBACK_REPLY."""
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        side_effect=[
            Response(200, text=empty_first_stream),
            Response(200, text=_ogx_cited_completion()),
        ]
    )
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    # The retry rate must be observable in oc logs: the retry is logged
    # distinctly at warning level (info records never reach a handler).
    assert "retrying once" in caplog.text
    deltas = [e for e in events if e["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "Check the BGP peer [1]."
    citations = [e for e in events if e["type"] == "citations"][0]["citations"]
    assert citations[0]["file_id"] == CITED_FILE_ID
    assert citations[0]["anchors"] == [1]
    assert citations[0]["consulted"] is False
    done = events[-1]
    assert done["type"] == "done"
    assert done["deps"] == {"status": "ok"}
    assert "eval_status" not in done
    assert FALLBACK_REPLY not in reply.text


@mock
async def test_transport_failure_is_not_retried():
    """Transport failures (non-200 / unreachable OGX) degrade immediately —
    the empty-completion retry must not re-issue them."""
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(return_value=Response(503))
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 1
    done = events[-1]
    assert done["deps"]["status"] == "degraded"
    assert "eval_status" not in done
    assert FALLBACK_REPLY in reply.text


@mock
async def test_guarded_production_empty_answer_degrades_instead_of_refusing():
    """Without an evaluation header, an empty completion must degrade.

    The policy_refusal scoring path is evaluation-only: a human user gets the
    fallback reply and a degraded terminal, never a silent refusal."""
    completion = _ogx_completion([], stream_text=False, content=[])
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        return_value=Response(200, text=completion)
    )
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    done = events[-1]
    assert done["type"] == "done"
    assert done["deps"]["status"] == "degraded"
    assert "eval_status" not in done
    assert REFUSAL_REPLY not in reply.text
    from noka_bff.services.chat_service import FALLBACK_REPLY

    assert FALLBACK_REPLY in reply.text


# ─── Empty-completion fallback (EMPTY_COMPLETION_FALLBACK) ─────────────
# The tuned model deterministically exhausts its tool budget and rambles to
# the output-token cap with no final answer (APPENG-7325); the identical
# retry reproduces the empty completion every time. "tools_disabled" re-asks
# with the file_search tool omitted and the top retrieved passages injected
# into the prompt, so the model can only answer from context.

SEARCH_URL = f"{OGX_URL}/v1/vector_stores/store/search"
SECOND_FILE_ID = "6f04d419-6c2b-558e-bd97-24fdf44e6ecf"


def _fallback_search_body() -> dict:
    return {
        "data": [
            {
                "file_id": CITED_FILE_ID,
                "filename": "ip-transport/bgp-flap-recovery.md",
                "score": 4.0,
                "content": [{"type": "text", "text": PASSAGE}],
            },
            {
                "file_id": SECOND_FILE_ID,
                "filename": "ran/gnb#chunk-0003-1a2b3c4d.md",
                "score": 1.5,
                "content": [{"type": "text", "text": "cell outage recovery procedure"}],
            },
        ]
    }


def _degraded_cited_completion() -> str:
    """A completed stream that answers from the injected passages: a marker
    citation, no file_search results (the tools were disabled)."""
    events = [
        {
            "type": "response.output_text.delta",
            "delta": f"Check the BGP peer <|{CITED_FILE_ID}|>.",
        },
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": ANSWER}],
                    }
                ]
            },
        },
    ]
    return "\n".join(f"data: {json.dumps(event)}" for event in events)


def _guarded_app(**fallback_settings) -> "object":
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
            **fallback_settings,
        )
    )
    moderation = app.state.guardrails
    moderation.healthy = AsyncMock(return_value=(True, ""))
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    return app


@mock
async def test_tools_disabled_fallback_answers_from_injected_passages(caplog):
    """The empty first attempt re-asks with tools omitted and the retrieved
    passages injected; the marker-cited answer renders with a full citation
    card backfilled from the injected passage, and the trigger is logged."""
    ChatService.degraded_retries_fired = 0
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        side_effect=[
            Response(200, text=_ogx_completion([], stream_text=False, content=[])),
            Response(200, text=_degraded_cited_completion()),
        ]
    )
    search = mock.post(SEARCH_URL).mock(return_value=Response(200, json=_fallback_search_body()))
    app = _guarded_app(empty_completion_fallback="tools_disabled")
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    bodies = [json.loads(call.request.content) for call in upstream.calls]
    assert bodies[0]["tool_choice"] == {"type": "file_search"}
    degraded = bodies[1]
    assert "tools" not in degraded
    assert "tool_choice" not in degraded
    assert "max_tool_calls" not in degraded
    assert degraded["reasoning"] == {"effort": "low"}
    assert degraded["temperature"] == pytest.approx(0.3)
    system_content = degraded["input"][0]["content"]
    assert f"<|{CITED_FILE_ID}|>" in system_content
    assert "do not call any tools" in system_content
    assert PASSAGE in system_content
    search_payload = json.loads(search.calls.last.request.content)
    assert search_payload["query"] == "BGP"
    assert search_payload["max_num_results"] == 8
    deltas = [e for e in events if e["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "Check the BGP peer [1]."
    (citations,) = [e["citations"] for e in events if e["type"] == "citations"]
    assert citations[0]["file_id"] == CITED_FILE_ID
    assert citations[0]["filename"] == "ip-transport/bgp-flap-recovery.md"
    assert citations[0]["quote"] == REDACTED_PASSAGE
    assert citations[0]["score"] == pytest.approx(1 - math.exp(-4.0))
    assert citations[0]["anchors"] == [1]
    assert events[-1]["type"] == "done"
    assert events[-1]["deps"] == {"status": "ok"}
    assert FALLBACK_REPLY not in reply.text
    assert "degraded retry #1" in caplog.text
    assert "mode=tools_disabled" in caplog.text


@mock
async def test_tools_disabled_fallback_recovers_from_response_failed(caplog):
    """A mid-stream generation failure — the served checkpoint's
    empty-argument tool calls crash OGX's tool executor (APPENG-7375) —
    goes through the same tools_disabled degraded retry instead of an
    identical re-roll that would crash again; the user gets a cited
    answer, never FALLBACK_REPLY."""
    ChatService.degraded_retries_fired = 0
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        side_effect=[
            Response(200, text=_ogx_response_failed()),
            Response(200, text=_degraded_cited_completion()),
        ]
    )
    mock.post(SEARCH_URL).mock(return_value=Response(200, json=_fallback_search_body()))
    app = _guarded_app(empty_completion_fallback="tools_disabled")
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    bodies = [json.loads(call.request.content) for call in upstream.calls]
    assert bodies[0]["tool_choice"] == {"type": "file_search"}
    degraded = bodies[1]
    assert "tools" not in degraded
    assert "tool_choice" not in degraded
    deltas = [e for e in events if e["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "Check the BGP peer [1]."
    assert events[-1]["type"] == "done"
    assert events[-1]["deps"] == {"status": "ok"}
    assert FALLBACK_REPLY not in reply.text
    assert "degraded retry #1" in caplog.text
    assert "generation failed" in caplog.text


@mock
async def test_tools_disabled_fallback_still_empty_degrades_production_chat():
    """The empty→fallback→empty path: the degraded attempt also completes
    without an answer, so production degrades — never a silent refusal."""
    empty_completion = _ogx_completion([], stream_text=False, content=[])
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        return_value=Response(200, text=empty_completion)
    )
    mock.post(SEARCH_URL).mock(return_value=Response(200, json=_fallback_search_body()))
    app = _guarded_app(empty_completion_fallback="tools_disabled")
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    done = events[-1]
    assert done["deps"]["status"] == "degraded"
    assert FALLBACK_REPLY in reply.text
    assert REFUSAL_REPLY not in reply.text


@mock
async def test_fallback_disarmed_by_search_outage_retries_identically(caplog):
    """A retrieval outage disarms the fallback: the retry is the identical
    request (today's behavior) instead of an answer-less degraded one."""
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        side_effect=[
            Response(200, text=_ogx_completion([], stream_text=False, content=[])),
            Response(200, text=_ogx_cited_completion()),
        ]
    )
    mock.post(SEARCH_URL).mock(return_value=Response(500))
    app = _guarded_app(empty_completion_fallback="tools_disabled")
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    bodies = [json.loads(call.request.content) for call in upstream.calls]
    assert bodies[1]["tools"] == bodies[0]["tools"]
    assert bodies[1]["tool_choice"] == {"type": "file_search"}
    deltas = [e for e in events if e["type"] == "delta"]
    assert "".join(d["text"] for d in deltas) == "Check the BGP peer [1]."
    assert "disarmed" in caplog.text
    assert FALLBACK_REPLY not in reply.text


@mock
async def test_tools_disabled_fallback_reports_injected_passages_as_eval_evidence():
    """The degraded completion carries no file_search telemetry; the
    injected passages become the request's retrieval evidence."""
    upstream = mock.post(f"{OGX_URL}/v1/responses").mock(
        side_effect=[
            Response(200, text=_ogx_completion([], stream_text=False, content=[])),
            Response(200, text=_degraded_cited_completion()),
        ]
    )
    mock.post(SEARCH_URL).mock(return_value=Response(200, json=_fallback_search_body()))
    app = _guarded_app(empty_completion_fallback="tools_disabled")
    request_id = str(uuid4())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post(
                "/api/chat",
                json={"message": "BGP"},
                headers={EVAL_REQUEST_HEADER: request_id},
            )

    events = parse_sse(reply.text)
    assert upstream.call_count == 2
    assert events[-2] == {
        "type": "eval_evidence",
        "request_id": request_id,
        "retrieved_contexts": [REDACTED_PASSAGE, "cell outage recovery procedure"],
    }
    assert events[-1]["eval_status"] == "ok"


@mock
async def test_tools_disabled_fallback_attaches_consulted_cards_when_no_markers_emitted():
    """When the degraded retry answers without emitting <|file_id|> markers,
    the injected passages still surface as hedged (consulted=True) citation cards."""
    plain_reply = _ogx_completion(
        [],
        stream_text=True,
        content=[{"type": "output_text", "text": "Check the BGP peer immediately."}],
    )
    mock.post(f"{OGX_URL}/v1/responses").mock(
        side_effect=[
            Response(200, text=_ogx_completion([], stream_text=False, content=[])),
            Response(200, text=plain_reply),
        ]
    )
    mock.post(SEARCH_URL).mock(return_value=Response(200, json=_fallback_search_body()))
    app = _guarded_app(empty_completion_fallback="tools_disabled")
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    (citations,) = [e["citations"] for e in events if e["type"] == "citations"]
    assert len(citations) == 2
    assert all(c["consulted"] is True for c in citations)
    assert citations[0]["file_id"] == CITED_FILE_ID
    assert citations[0]["filename"] == "ip-transport/bgp-flap-recovery.md"
    assert citations[0]["quote"] == REDACTED_PASSAGE


@mock
async def test_tools_disabled_fallback_deduplicates_consulted_cards_by_filename():
    """Multiple chunks of the same runbook (distinct file_ids, same normalized
    filename) must collapse to one consulted=True citation card keeping the
    first (highest-scored) chunk."""
    plain_reply = _ogx_completion(
        [],
        stream_text=True,
        content=[{"type": "output_text", "text": "Check the BGP peer immediately."}],
    )
    mock.post(f"{OGX_URL}/v1/responses").mock(
        side_effect=[
            Response(200, text=_ogx_completion([], stream_text=False, content=[])),
            Response(200, text=plain_reply),
        ]
    )
    duplicate_chunks = {
        "data": [
            {
                "file_id": CITED_FILE_ID,
                "filename": "ip-transport/bgp-flap-recovery#chunk-0001-aaaa1111.md",
                "score": 4.0,
                "content": [{"type": "text", "text": PASSAGE}],
            },
            {
                "file_id": SECOND_FILE_ID,
                "filename": "ip-transport/bgp-flap-recovery#chunk-0002-bbbb2222.md",
                "score": 2.5,
                "content": [{"type": "text", "text": "Secondary BGP chunk details."}],
            },
        ]
    }
    mock.post(SEARCH_URL).mock(return_value=Response(200, json=duplicate_chunks))
    app = _guarded_app(empty_completion_fallback="tools_disabled")
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post("/api/chat", json={"message": "BGP"})

    events = parse_sse(reply.text)
    (citations,) = [e["citations"] for e in events if e["type"] == "citations"]
    assert len(citations) == 1
    assert citations[0]["consulted"] is True
    assert citations[0]["file_id"] == CITED_FILE_ID
    assert citations[0]["filename"] == "ip-transport/bgp-flap-recovery.md"
    assert citations[0]["quote"] == REDACTED_PASSAGE


@pytest.mark.parametrize(
    ("rail", "expected_reply"),
    [(OFF_TOPIC_RAIL, OFF_TOPIC_REPLY), ("detect_sensitive_data", BLOCKED_REPLY)],
)
@mock
async def test_input_refusal_matches_the_blocking_rail(rail, expected_reply):
    moderator = mock.post("http://guardrails-test:8000/v1/checks").mock(
        side_effect=[
            Response(200, json={"status": "passed", "content": HEALTH_CANARY_TEXT}),
            Response(200, json={"status": "blocked", "rail": rail}),
        ]
    )
    app = create_app(
        Settings(
            ogx_base_url=OGX_URL,
            ogx_model="candidate",
            ogx_vector_store_id="store",
            guardrails_base_url="http://guardrails-test:8000",
            guardrails_enabled=True,
            eval_evidence_enabled=True,
        )
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post(
                "/api/chat",
                json={"message": "test input"},
                headers={EVAL_REQUEST_HEADER: str(uuid4())},
            )

    events = parse_sse(reply.text)
    assert moderator.call_count == 2
    assert events[-2] == {"type": "delta", "text": expected_reply}
    assert events[-1]["model"] is None
    assert events[-1]["eval_status"] == "policy_refusal"
