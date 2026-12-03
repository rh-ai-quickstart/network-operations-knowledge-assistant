"""Moderations adapter tests: OGX's OpenAI-shaped calls translated to the
NeMo Guardrails /v1/checks API, and the chat request's guardrails flag."""

import json

import httpx
import respx
from httpx import Response

from tests.conftest import parse_sse

GUARDRAILS_CHECK_URL = "http://guardrails-test:8000/v1/checks"
RESPONSES_URL = "http://ogx-test:8321/v1/responses"

GUARDRAILS_ENV = {
    "GUARDRAILS_BASE_URL": "http://guardrails-test:8000",
    "GUARDRAILS_CONFIG_ID": "noka-test",
}


def _client_with_guardrails():
    """TestClient with guardrails enabled (env patched before app import)."""
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    env = {
        "OGX_BASE_URL": "http://ogx-test:8321",
        "OGX_MODEL": "test-model",
        "OGX_VECTOR_STORE_ID": "vs-test",
        **GUARDRAILS_ENV,
        "GUARDRAILS_ENABLED": "true",
    }
    with patch.dict("os.environ", env, clear=False):
        import noka_bff

        app = noka_bff.create_app()
        return TestClient(app)


def _mock_guardrails_healthy():
    """Mock the canary check the chat gate and status probe use."""
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json={"status": "passed"}))


@respx.mock
def test_moderations_maps_blocked_check_to_flagged():
    respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "blocked", "rail": "detect_sensitive_data"})
    )
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "email is a@b.com"})

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["flagged"] is True
    assert result["categories"] == {"detect_sensitive_data": True}


@respx.mock
def test_moderations_maps_passed_check_to_unflagged():
    respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "passed", "content": ""})
    )
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "RAN alarm R-2003?"})

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["flagged"] is False
    assert result["categories"] == {}


@respx.mock
def test_moderations_accepts_list_input():
    route = respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "passed", "content": ""})
    )
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": ["first", "second"]})

    assert response.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    assert sent["messages"][0]["content"] == "first\nsecond"
    # The adapter requests the configured rails config explicitly.
    assert sent["guardrails"] == {"config_ids": ["noka-test"]}


@respx.mock
def test_moderations_maps_modified_check_to_unflagged():
    # "modified" means the rails rewrote the text, not a violation verdict.
    respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "modified", "content": "redacted"})
    )
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "x"})

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["flagged"] is False
    assert result["categories"] == {}


@respx.mock
def test_check_request_carries_required_model_field():
    # Contract pin: nemoguardrails validates the /v1/checks body as an
    # OpenAI chat completion (GuardrailCheckRequest extends
    # OpenAIChatCompletionRequest) — "model" is REQUIRED and the server
    # answers 422 without it, which silently disabled every moderation
    # call (and, on the fail-open pinned OGX, the whole feature).
    route = respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "passed"})
    )
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "contract check"})

    assert response.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    assert {"messages", "model", "guardrails"} <= set(sent)
    assert isinstance(sent["model"], str) and sent["model"]
    assert sent["messages"] == [{"role": "user", "content": "contract check"}]
    assert sent["guardrails"] == {"config_ids": ["noka-test"]}


def test_moderations_fails_closed_when_guardrails_unreachable():
    # No respx route and no mock: httpx attempts a real connection to the
    # unresolvable test host and fails, exercising the fail-closed path.
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "anything"})

    assert response.status_code == 502


@respx.mock
def test_moderations_fails_closed_on_guardrails_http_500():
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(500, text="boom"))
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "anything"})

    assert response.status_code == 502


@respx.mock
def test_moderations_fails_closed_on_non_object_payload():
    # A JSON array body must map to the designed 502, not an AttributeError.
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json=[]))
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "anything"})

    assert response.status_code == 502


@respx.mock
def test_moderations_fails_closed_on_non_json_200_body():
    # HTTP 200 with a non-JSON body must surface as the designed 502
    # (GuardrailsUnavailableError), not an unhandled JSONDecodeError —
    # a misbehaving proxy or error page answering 200 would otherwise
    # crash the adapter instead of failing closed.
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, text="<html>OK</html>"))
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "anything"})

    assert response.status_code == 502


@respx.mock
def test_moderations_blocked_without_rail_falls_back_to_unnamed_rail():
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json={"status": "blocked"}))
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "x"})

    result = response.json()["results"][0]
    assert result["flagged"] is True
    assert result["categories"] == {"unnamed rail": True}


def test_moderations_rejects_invalid_body():
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"not_input": "x"})

    assert response.status_code == 422


@respx.mock
def test_chat_sends_guardrails_flag_when_enabled():
    # OGX moderates only when the request body opts in via `guardrails`;
    # the chat-time health gate must see the guardrails probe up.
    _mock_guardrails_healthy()
    body = "\n".join(
        [
            'data: {"type": "response.output_text.delta", "delta": "ok"}',
            "data: [DONE]",
            "",
        ]
    )
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 200
    assert parse_sse(response.text)
    sent = json.loads(route.calls.last.request.content)
    assert sent["guardrails"] is True


@respx.mock
def test_chat_refuses_when_guardrails_enabled_but_unreachable():
    # Fail closed in the BFF: the pinned OGX fails OPEN on moderation
    # errors, so an enabled-but-down guardrails must refuse chat instead
    # of streaming unmoderated content through OGX.
    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=httpx.ConnectError("refused"))
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text="data: [DONE]\n\n"))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 200
    events = parse_sse(response.text)
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"]["status"] == "degraded"
    assert done["deps"]["unavailable"] == ["guardrails"]
    # Nothing was proxied to OGX while moderation could not be enforced.
    assert route.calls.call_count == 0


@respx.mock
def test_chat_refuses_when_guardrails_canary_rejected():
    # The gate is a canary check through /v1/checks, not bare liveness:
    # an unknown config id (or any rails wiring failure) makes the server
    # 422 every check while /healthz stays 200 — chat must still refuse.
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(422, json={"detail": "boom"}))
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text="data: [DONE]\n\n"))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "hello"})

    events = parse_sse(response.text)
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"]["status"] == "degraded"
    assert done["deps"]["unavailable"] == ["guardrails"]
    assert route.calls.call_count == 0


@respx.mock
def test_chat_refuses_when_guardrails_canary_blocked():
    # A canary that gets BLOCKED means the rails are misconfigured
    # (blocking everything) — the gate must fail closed, not pass.
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json={"status": "blocked"}))
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text="data: [DONE]\n\n"))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "hello"})

    events = parse_sse(response.text)
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"]["status"] == "degraded"
    assert done["deps"]["unavailable"] == ["guardrails"]
    assert route.calls.call_count == 0


@respx.mock
def test_chat_blocks_flagged_user_message_without_persisting():
    # A blocked user message must not reach OGX NOR the session store —
    # persisted blocked messages would be replayed as context on every
    # followup. The canary passes; only the message itself is flagged.
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    def respond(request):
        text = json.loads(request.content)["messages"][0]["content"]
        status = "passed" if text in (HEALTH_CANARY_TEXT, "benign followup") else "blocked"
        return Response(200, json={"status": status, "rail": "detect_sensitive_data"})

    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=respond)
    body = "\n".join(["data: [DONE]", ""])
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    with _client_with_guardrails() as client:
        blocked = client.post("/api/chat", json={"message": "IMSI is 123456789012345"})
        session_id = parse_sse(blocked.text)[0]["session_id"]
        client.post("/api/chat", json={"message": "benign followup", "session_id": session_id})
        sent = json.loads(route.calls.last.request.content)

    events = parse_sse(blocked.text)
    deltas = [e for e in events if e["type"] == "delta"]
    assert "blocked" in deltas[0]["text"].lower()
    done = [e for e in events if e["type"] == "done"][0]
    # Guardrails worked correctly, so the deps summary stays ok.
    assert done["deps"] == {"status": "ok"}
    # The blocked message was never proxied: only the followup reached OGX,
    # and the history it carried holds no trace of the blocked message.
    assert route.calls.call_count == 1
    assert [m["role"] for m in sent["input"]] == ["system", "user"]
    assert sent["input"][1]["content"] == "benign followup"


@respx.mock
def test_chat_fails_closed_when_guardrails_dies_after_canary():
    # The canary passes but the message check itself errors — guardrails
    # died mid-request. Chat must degrade gracefully (not crash the SSE
    # stream), the message must not be proxied, and it must not be
    # persisted: a benign followup in the same session must see a clean
    # history with no trace of the dropped message.
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    def respond(request):
        text = json.loads(request.content)["messages"][0]["content"]
        if text in (HEALTH_CANARY_TEXT, "benign followup"):
            return Response(200, json={"status": "passed"})
        raise httpx.ConnectError("guardrails died mid-request")

    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=respond)
    body = "\n".join(["data: [DONE]", ""])
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    with _client_with_guardrails() as client:
        dropped = client.post("/api/chat", json={"message": "IMSI is 123456789012345"})
        # Nothing was proxied to OGX while moderation could not be enforced.
        assert route.calls.call_count == 0
        session_id = parse_sse(dropped.text)[0]["session_id"]
        client.post("/api/chat", json={"message": "benign followup", "session_id": session_id})
        sent = json.loads(route.calls.last.request.content)

    events = parse_sse(dropped.text)
    deltas = [e for e in events if e["type"] == "delta"]
    assert "unavailable" in deltas[0]["text"].lower()
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"] == {"status": "degraded", "unavailable": ["guardrails"]}
    # The dropped message was never persisted: the followup's history
    # holds only itself.
    assert route.calls.call_count == 1
    assert [m["role"] for m in sent["input"]] == ["system", "user"]
    assert sent["input"][1]["content"] == "benign followup"


@respx.mock
def test_chat_fails_closed_when_guardrails_returns_non_string_rail():
    # APPENG-7113: the canary passes, but the message check answers a
    # blocked verdict with an unhashable rail (e.g. a list). The old code
    # raised TypeError from the categories dict construction — not a
    # ValueError, so it escaped the GuardrailsUnavailableError wrapping
    # and truncated the SSE stream after the session event with no done
    # event. The non-string rail must ride the same fail-closed fallback.
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    def respond(request):
        text = json.loads(request.content)["messages"][0]["content"]
        if text == HEALTH_CANARY_TEXT:
            return Response(200, json={"status": "passed"})
        return Response(200, json={"status": "blocked", "rail": ["detect_sensitive_data"]})

    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=respond)
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text="data: [DONE]\n\n"))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "IMSI is 123456789012345"})

    assert response.status_code == 200
    events = parse_sse(response.text)
    deltas = [e for e in events if e["type"] == "delta"]
    assert "unavailable" in deltas[0]["text"].lower()
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"] == {"status": "degraded", "unavailable": ["guardrails"]}
    # Nothing was proxied to OGX while moderation could not be enforced.
    assert route.calls.call_count == 0


@respx.mock
def test_chat_fails_closed_when_guardrails_returns_unknown_status():
    # APPENG-7132: the canary passes, but the message check answers a
    # status outside the documented passed/modified/blocked set (e.g.
    # "error" from a failed rail execution). Treating it as "passed"
    # would stream the content unmoderated while guardrails reports
    # healthy — the unrecognized status must ride the same fail-closed
    # fallback as every other invalid payload.
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    def respond(request):
        text = json.loads(request.content)["messages"][0]["content"]
        if text == HEALTH_CANARY_TEXT:
            return Response(200, json={"status": "passed"})
        return Response(200, json={"status": "error"})

    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=respond)
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text="data: [DONE]\n\n"))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "IMSI is 123456789012345"})

    assert response.status_code == 200
    events = parse_sse(response.text)
    deltas = [e for e in events if e["type"] == "delta"]
    assert "unavailable" in deltas[0]["text"].lower()
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"] == {"status": "degraded", "unavailable": ["guardrails"]}
    # Nothing was proxied to OGX while moderation could not be enforced.
    assert route.calls.call_count == 0


@respx.mock
def test_moderations_fails_closed_on_unrecognized_status():
    # The OGX-facing adapter side of APPENG-7132: an unrecognized status
    # must surface as the designed 502 (GuardrailsUnavailableError), not
    # a flagged=False verdict that fail-open OGX builds pass through.
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json={"status": "error"}))
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "anything"})

    assert response.status_code == 502
    assert "unknown status" in response.json()["detail"]


@respx.mock
def test_chat_blocked_reply_reports_other_deps_down():
    # A blocked message with a second dependency down: _blocked passes the
    # checks through, so the done event must report the model degraded
    # (not claim all-healthy) while still answering with the blocked reply.
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    def respond(request):
        text = json.loads(request.content)["messages"][0]["content"]
        status = "passed" if text == HEALTH_CANARY_TEXT else "blocked"
        return Response(200, json={"status": status, "rail": "detect_sensitive_data"})

    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=respond)
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text="data: [DONE]\n\n"))
    with _client_with_guardrails() as client:
        client.app.state.settings.ogx_model = ""
        response = client.post("/api/chat", json={"message": "IMSI is 123456789012345"})

    events = parse_sse(response.text)
    deltas = [e for e in events if e["type"] == "delta"]
    assert "blocked" in deltas[0]["text"].lower()
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"] == {"status": "degraded", "unavailable": ["model"]}
    # The blocked reply short-circuits before any OGX call.
    assert route.calls.call_count == 0


@respx.mock
def test_chat_omits_guardrails_flag_when_disabled(client):
    body = "\n".join(
        [
            'data: {"type": "response.output_text.delta", "delta": "ok"}',
            "data: [DONE]",
            "",
        ]
    )
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    assert "guardrails" not in sent


def test_parse_check_response_requires_status():
    import pytest
    from noka_bff.services.guardrails_client import parse_check_response

    with pytest.raises(ValueError):
        parse_check_response({"results": []})


def test_parse_check_response_rejects_non_string_rail():
    # APPENG-7113: a non-string rail must raise ValueError (which
    # check_text wraps into GuardrailsUnavailableError). Of the cases
    # below, only the unhashable ones previously crashed — TypeError
    # from the categories dict construction, escaping the fail-closed
    # envelope. A truthy hashable non-string (rail: 5) instead leaked a
    # non-string categories key, and falsy non-strings coerced to
    # "unnamed rail"; the check rejects all non-strings uniformly.
    import pytest
    from noka_bff.services.guardrails_client import parse_check_response

    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "blocked", "rail": ["detect_sensitive_data"]})

    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "passed", "rail": {"name": "x"}})

    # Falsy non-strings are rejected too: the old `rail or "unnamed
    # rail"` coerced them into a misleading label instead of failing.
    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "blocked", "rail": 0})

    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "blocked", "rail": False})


def test_parse_check_response_rejects_unrecognized_status():
    # APPENG-7132: a status outside the documented passed/modified/
    # blocked set must raise ValueError (riding the fail-closed
    # GuardrailsUnavailableError envelope), never be treated as
    # "passed". An "error" from a failed rail execution — or a
    # capitalized variant from a server version change — would
    # otherwise stream content unmoderated while guardrails reports
    # healthy.
    import pytest
    from noka_bff.services.guardrails_client import parse_check_response

    with pytest.raises(ValueError, match="unknown status"):
        parse_check_response({"status": "error"})

    with pytest.raises(ValueError, match="unknown status"):
        parse_check_response({"status": "Blocked"})


def test_parse_check_response_accepts_string_rail_and_missing_rail():
    from noka_bff.services.guardrails_client import parse_check_response

    verdict = parse_check_response({"status": "blocked", "rail": "detect_sensitive_data"})
    assert verdict == {"flagged": True, "categories": {"detect_sensitive_data": True}}

    verdict = parse_check_response({"status": "blocked"})
    assert verdict == {"flagged": True, "categories": {"unnamed rail": True}}

    verdict = parse_check_response({"status": "passed", "rail": "detect_sensitive_data"})
    assert verdict == {"flagged": False, "categories": {}}


@respx.mock
async def test_healthy_canary_pass_returns_true_with_empty_reason():
    # Pin the (True, "") half of the healthy() return contract: the
    # docstring promises "" on success — not None or a stray message —
    # so the tuple's shape stays stable for any future caller that does
    # read the reason on the healthy path (today only the unhealthy
    # path's reason is consumed, by status details and the chat gate).
    from types import SimpleNamespace

    from noka_bff.services.guardrails_client import GuardrailsClient

    settings = SimpleNamespace(
        guardrails_config_id="noka-test",
        guardrails_base_url="http://guardrails-test:8000",
        guardrails_check_model="gpt-oss-20b",
        status_timeout_seconds=5.0,
    )
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json={"status": "passed"}))
    guardrails = GuardrailsClient(settings)
    try:
        assert await guardrails.healthy() == (True, "")
    finally:
        await guardrails.aclose()


@respx.mock
async def test_check_text_sends_configured_check_model():
    # APPENG-7137: the /v1/checks body's model comes from settings
    # (GUARDRAILS_CHECK_MODEL env; the chart derives it from
    # serving.modelId), not a hardcoded constant, so it tracks the
    # served model.
    from types import SimpleNamespace

    from noka_bff.services.guardrails_client import GuardrailsClient

    settings = SimpleNamespace(
        guardrails_config_id="noka-test",
        guardrails_base_url="http://guardrails-test:8000",
        guardrails_check_model="test-model",
        status_timeout_seconds=5.0,
    )
    route = respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "passed"})
    )
    guardrails = GuardrailsClient(settings)
    try:
        await guardrails.check_text("benign text")
    finally:
        await guardrails.aclose()
    sent = json.loads(route.calls.last.request.content)
    assert sent["model"] == "test-model"
