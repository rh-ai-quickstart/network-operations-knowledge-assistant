"""The private evaluator receives only approved same-request passages."""

import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient, Response
from noka_bff import create_app
from noka_bff.config import Settings
from noka_bff.routes.chat import EVAL_REQUEST_HEADER
from noka_bff.services.chat_service import BLOCKED_REPLY, OFF_TOPIC_RAIL, OFF_TOPIC_REPLY
from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT
from respx import mock

from tests.conftest import parse_sse

OGX_URL = "http://eval-ogx:8321"
PASSAGE = "Identify the flapping BGP peer."
ANSWER = "Check the BGP peer."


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
    moderation.moderate_text = AsyncMock(side_effect=lambda value: value)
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
        "retrieved_contexts": [PASSAGE],
    }
    assert events[-1]["request_id"] == request_id
    assert events[-1]["eval_status"] == "ok"
    assert PASSAGE not in normal_response.text
    moderation.moderate_text.assert_any_await(PASSAGE)


@pytest.mark.parametrize(
    "part", [{"type": "output_text", "text": ANSWER}, {"type": "refusal", "refusal": ANSWER}, None]
)
@mock
async def test_guarded_completion_only_output_is_moderated_or_fails_closed(part):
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
    moderation.moderate_text = AsyncMock(side_effect=lambda value: value)
    moderation.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post(
                "/api/chat", json={"message": "BGP"}, headers={EVAL_REQUEST_HEADER: str(uuid4())}
            )

    events = parse_sse(reply.text)
    assert upstream.call_count == (1 if part else 2)
    assert events[-1]["eval_status"] == ("ok" if part else "error")
    assert (ANSWER in reply.text) is bool(part)
    if part:
        moderation.moderate_text.assert_any_await(ANSWER)
    else:
        assert not any(event["type"] == "eval_evidence" for event in events)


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


@mock
async def test_eval_evidence_moderation_blocks_publication_of_the_draft():
    mock.post(f"{OGX_URL}/v1/responses").mock(
        return_value=Response(200, text=_ogx_completion([{"text": PASSAGE}]))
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
    app.state.guardrails.moderate_text = AsyncMock(
        side_effect=lambda value: None if value == PASSAGE else value
    )
    app.state.guardrails.moderate_with_rail = AsyncMock(side_effect=lambda value: (value, None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            reply = await client.post(
                "/api/chat", json={"message": "BGP"}, headers={EVAL_REQUEST_HEADER: str(uuid4())}
            )
    assert PASSAGE not in reply.text
    assert ANSWER not in reply.text
    assert parse_sse(reply.text)[-1]["deps"] == {
        "status": "degraded",
        "unavailable": ["guardrails"],
    }
