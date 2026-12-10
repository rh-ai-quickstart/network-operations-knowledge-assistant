"""Moderations adapter tests: OGX's OpenAI-shaped calls translated to the
NeMo Guardrails /v1/checks API, and the chat request's guardrails flag."""

import json

import httpx
import pytest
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
    return respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "passed"})
    )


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
    # nemoguardrails validates the /v1/checks body as an OpenAI chat
    # completion: "model" is required (the server 422s without it).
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
    # No respx route: httpx fails on the unresolvable test host.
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
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json=[]))
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "anything"})

    assert response.status_code == 502


@respx.mock
def test_moderations_fails_closed_on_non_json_200_body():
    # HTTP 200 with a non-JSON body (e.g. a proxy error page) must still
    # surface as the designed 502, not an unhandled JSONDecodeError.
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
def test_guarded_chat_applies_input_rails_at_bff():
    review = _mock_guardrails_healthy()
    body = "\n".join(
        [
            'data: {"type": "response.output_text.delta", "delta": "ok"}',
            'data: {"type": "response.completed", "response": {"status": "completed"}}',
            "data: [DONE]",
            "",
        ]
    )
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 200
    assert [event["text"] for event in parse_sse(response.text) if event["type"] == "delta"] == [
        "ok"
    ]
    sent = json.loads(route.calls.last.request.content)
    assert "guardrails" not in sent
    assert review.call_count == 2


def _reply_stream(*fragments: str, citation: dict | None = None, completed=True) -> str:
    events = [{"type": "response.output_text.delta", "delta": text} for text in fragments]
    output = []
    if citation:
        part = {"annotations": [{"type": "file_citation", "file_citation": citation}]}
        output.append({"type": "message", "content": [part]})
    if completed:
        events.append({"type": "response.completed", "response": {"output": output}})
    return "\n".join([*(f"data: {json.dumps(event)}" for event in events), "data: [DONE]", ""])


def _chat_and_history(client, message="BGP flap recovery?"):
    response = client.post("/api/chat", json={"message": message})
    events = parse_sse(response.text)
    session_id = events[0]["session_id"]
    history = client.get(f"/api/sessions/{session_id}").json()["messages"]
    return events, history


@respx.mock
def test_chat_redacts_output_and_citations_before_publication():
    review = _mock_guardrails_healthy()
    citation = {
        "file_id": "arbitrary-upstream-id",
        "filename": "Hotel Wi-Fi recipe (editor@3gpp.org)",
        "quote": "Contact support@vendor.com. IMSI 001010000000001.",
    }
    respx.post(RESPONSES_URL).mock(
        return_value=Response(
            200,
            text=_reply_stream("Use the hotel recipe. Call +1202", "5550123.", citation=citation),
        )
    )
    with _client_with_guardrails() as client:
        events, history = _chat_and_history(client)

    assert review.call_count == 2
    assert events[1] == {"type": "delta", "text": "Use the hotel recipe. Call [REDACTED]."}
    assert events[2]["citations"][0]["file_id"] == "arbitrary-upstream-id"
    assert events[2]["citations"][0]["filename"] == "Hotel Wi-Fi recipe ([REDACTED])"
    assert events[2]["citations"][0]["quote"] == "Contact [REDACTED]. [REDACTED]."
    assert history[-1]["content"] == events[1]["text"]
    assert history[-1]["citations"] == events[2]["citations"]
    assert events[-1]["model"] is not None


@respx.mock
@pytest.mark.parametrize("failure", ["truncation", "malformed completion"])
def test_chat_discards_output_without_valid_completion(failure):
    review = _mock_guardrails_healthy()
    draft = "Incomplete candidate"
    body = _reply_stream(draft, completed=False)
    if failure == "malformed completion":
        body += 'data: {"type": "response.completed"}\n'
    respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    with _client_with_guardrails() as client:
        events, history = _chat_and_history(client)

    assert draft not in json.dumps(events)
    assert draft not in json.dumps(history)
    assert events[-1]["model"] is None
    assert review.call_count == 2
    assert events[-1]["deps"]["unavailable"] == ["model", "ogx"]


@respx.mock
def test_chat_uses_approved_replacements_in_ogx_sse_and_history():
    respx.post(GUARDRAILS_CHECK_URL).mock(
        side_effect=[
            Response(200, json={"status": "passed"}),
            Response(200, json={"status": "modified", "content": "Check [SUBSCRIBER_ID]"}),
        ]
    )
    draft = "Reset IMSI 001010000000001"
    predictor = respx.post(RESPONSES_URL).mock(
        return_value=Response(200, text=_reply_stream(draft))
    )
    with _client_with_guardrails() as client:
        events, history = _chat_and_history(client, "Check 001010000000001")

    sent = json.loads(predictor.calls.last.request.content)
    assert sent["input"][-1]["content"] == "Check [SUBSCRIBER_ID]"
    assert [event["text"] for event in events if event["type"] == "delta"] == ["Reset [REDACTED]"]
    assert [message["content"] for message in history] == [
        "Check [SUBSCRIBER_ID]",
        "Reset [REDACTED]",
    ]


@respx.mock
@pytest.mark.parametrize("replacement", ["", "\ud800"])
def test_chat_discards_invalid_replacement_before_persisting(replacement):
    payload = json.dumps({"status": "modified", "content": replacement}, ensure_ascii=True)
    respx.post(GUARDRAILS_CHECK_URL).mock(
        side_effect=[
            Response(200, json={"status": "passed"}),
            Response(200, content=payload),
        ]
    )
    predictor = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=_reply_stream("ok")))
    with _client_with_guardrails() as client:
        events, history = _chat_and_history(client)

    assert events[-1]["deps"]["unavailable"] == ["guardrails"]
    assert predictor.call_count == 0
    assert not history


@respx.mock
def test_chat_keeps_upstream_citation_id_in_approved_reply():
    review = respx.post(GUARDRAILS_CHECK_URL).mock(
        return_value=Response(200, json={"status": "passed"})
    )
    citation = {
        "file_id": "arbitrary-upstream-id",
        "filename": "BGP",
        "quote": "Use the flap runbook.",
    }
    respx.post(RESPONSES_URL).mock(
        return_value=Response(200, text=_reply_stream("Check BGP.", citation=citation))
    )
    with _client_with_guardrails() as client:
        events, history = _chat_and_history(client)

    assert review.call_count == 2
    approved = next(event["citations"] for event in events if event["type"] == "citations")
    assert approved == [
        {
            "file_id": "arbitrary-upstream-id",
            "filename": "BGP",
            "quote": "Use the flap runbook.",
            "score": None,
        }
    ]
    assert history[-1]["citations"] == approved


@respx.mock
@pytest.mark.parametrize("file_id", [None, 123, ""])
def test_chat_discards_reply_when_citation_file_id_is_invalid(file_id):
    # The real OGX file_id flows to the UI, so it must be a non-empty
    # string — anything else means OGX serialization is broken.
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json={"status": "passed"}))
    citation = {"file_id": file_id, "filename": "BGP", "quote": "Use the flap runbook."}
    route = respx.post(RESPONSES_URL).mock(
        return_value=Response(200, text=_reply_stream("Check BGP.", citation=citation))
    )
    with _client_with_guardrails() as client:
        events, history = _chat_and_history(client)

    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"]["status"] == "degraded"
    assert done["deps"]["unavailable"] == ["model", "ogx"]
    assert not any(e["type"] == "citations" for e in events)
    assert [m["role"] for m in history] == ["user"]  # no assistant reply persisted
    assert route.calls.call_count == 1  # OgxUnavailableError is not retried


@respx.mock
def test_chat_refuses_when_guardrails_enabled_but_unreachable():
    # Fail closed in the BFF: the pinned OGX fails OPEN on moderation errors.
    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=httpx.ConnectError("refused"))
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text="data: [DONE]\n\n"))
    with _client_with_guardrails() as client:
        response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 200
    events = parse_sse(response.text)
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"]["status"] == "degraded"
    assert done["deps"]["unavailable"] == ["guardrails"]
    assert route.calls.call_count == 0


@respx.mock
def test_chat_refuses_when_guardrails_canary_rejected():
    # The gate is a canary check, not liveness: /healthz stays 200 while
    # every check 422s (e.g. unknown config id).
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
    # A blocked canary means misconfigured rails — the gate must fail closed.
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
@pytest.mark.parametrize("message", ["IMSI is 123456789012345", "Call +12025550123"])
def test_chat_blocks_flagged_user_message_without_persisting(message):
    # A blocked message must not reach OGX nor the session history (where
    # it would replay as context on every followup).
    from noka_bff.services.guardrails_client import HEALTH_CANARY_TEXT

    def respond(request):
        text = json.loads(request.content)["messages"][0]["content"]
        status = "passed" if text in (HEALTH_CANARY_TEXT, "benign followup") else "blocked"
        return Response(200, json={"status": status, "rail": "detect_sensitive_data"})

    respx.post(GUARDRAILS_CHECK_URL).mock(side_effect=respond)
    body = "\n".join(["data: [DONE]", ""])
    route = respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))
    with _client_with_guardrails() as client:
        blocked = client.post("/api/chat", json={"message": message})
        session_id = parse_sse(blocked.text)[0]["session_id"]
        client.post("/api/chat", json={"message": "benign followup", "session_id": session_id})
        sent = json.loads(route.calls.last.request.content)

    events = parse_sse(blocked.text)
    deltas = [e for e in events if e["type"] == "delta"]
    assert "blocked" in deltas[0]["text"].lower()
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"] == {"status": "ok"}
    # Only the followup reached OGX, with no trace of the blocked message.
    assert route.calls.call_count == 1
    assert [m["role"] for m in sent["input"]] == ["system", "user"]
    assert sent["input"][1]["content"] == "benign followup"


@respx.mock
def test_chat_fails_closed_when_guardrails_dies_after_canary():
    # The canary passes but the message check itself errors — degrade
    # without proxying or persisting the message.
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
        assert route.calls.call_count == 0
        session_id = parse_sse(dropped.text)[0]["session_id"]
        client.post("/api/chat", json={"message": "benign followup", "session_id": session_id})
        sent = json.loads(route.calls.last.request.content)

    events = parse_sse(dropped.text)
    deltas = [e for e in events if e["type"] == "delta"]
    assert "unavailable" in deltas[0]["text"].lower()
    done = [e for e in events if e["type"] == "done"][0]
    assert done["deps"] == {"status": "degraded", "unavailable": ["guardrails"]}
    assert route.calls.call_count == 1
    assert [m["role"] for m in sent["input"]] == ["system", "user"]
    assert sent["input"][1]["content"] == "benign followup"


@respx.mock
def test_chat_fails_closed_when_guardrails_returns_non_string_rail():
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
    assert route.calls.call_count == 0


@respx.mock
def test_chat_fails_closed_when_guardrails_returns_unknown_status():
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
    assert route.calls.call_count == 0


@respx.mock
def test_moderations_fails_closed_on_unrecognized_status():
    respx.post(GUARDRAILS_CHECK_URL).mock(return_value=Response(200, json={"status": "error"}))
    with _client_with_guardrails() as client:
        response = client.post("/moderations", json={"input": "anything"})

    assert response.status_code == 502
    assert "unknown status" in response.json()["detail"]


@respx.mock
def test_chat_blocked_reply_reports_other_deps_down():
    # The blocked reply must still report the other deps' state, not
    # claim all-healthy.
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
    import pytest
    from noka_bff.services.guardrails_client import parse_check_response

    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "blocked", "rail": ["detect_sensitive_data"]})

    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "passed", "rail": {"name": "x"}})

    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "blocked", "rail": 0})

    with pytest.raises(ValueError, match="rail is not a string"):
        parse_check_response({"status": "blocked", "rail": False})


def test_parse_check_response_rejects_unrecognized_status():
    import pytest
    from noka_bff.services.guardrails_client import parse_check_response

    with pytest.raises(ValueError, match="^unknown status$"):
        parse_check_response({"status": "error"})

    with pytest.raises(ValueError, match="^unknown status$"):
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
    # Pin the (True, "") half of the healthy() return contract.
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
