"""Services-status endpoint tests: probes, degradation, unknown config."""

import httpx
import respx
from httpx import Response

OGX_HEALTH_URL = "http://ogx-test:8321/v1/health"
MODEL_HEALTH_URL = "http://llama-server:8080/health"
S4_HEALTH_URL = "http://s4:7480"

EXPECTED_SERVICES = {"bff", "ogx", "model", "vector-store", "s4", "mlflow", "guardrails"}


def service_entry(body: dict, name: str) -> dict:
    return next(service for service in body["services"] if service["name"] == name)


def mock_up(url: str) -> None:
    respx.get(url).mock(return_value=Response(200))


@respx.mock
def test_status_all_configured_services_up(client):
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)

    response = client.get("/api/status")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert {service["name"] for service in body["services"]} == EXPECTED_SERVICES
    # guardrails is disabled in the default test settings -> unknown
    not_probed = {"mlflow", "guardrails"}
    probed = [service for service in body["services"] if service["name"] not in not_probed]
    assert all(service["status"] == "up" for service in probed)
    # bff (self) and vector-store (name lookup) are not plain HTTP probes
    http_probed = [service for service in probed if service["name"] not in {"vector-store", "bff"}]
    assert all(service["latency_ms"] is not None for service in http_probed)
    assert body["checked_at"] > 0


@respx.mock
def test_status_reports_unreachable_services_as_degraded(client):
    mock_up(OGX_HEALTH_URL)
    respx.get(MODEL_HEALTH_URL).mock(side_effect=httpx.ConnectError("refused"))
    respx.get(S4_HEALTH_URL).mock(side_effect=httpx.ConnectError("refused"))

    body = client.get("/api/status").json()

    assert body["status"] == "degraded"
    assert set(body["unavailable"]) == {"model", "s4"}
    assert service_entry(body, "model")["status"] == "down"
    assert "refused" in service_entry(body, "model")["detail"]


@respx.mock
def test_status_treats_http_500_as_down(client):
    respx.get(OGX_HEALTH_URL).mock(return_value=Response(500))
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)

    body = client.get("/api/status").json()

    assert body["status"] == "degraded"
    assert service_entry(body, "ogx")["status"] == "down"
    assert "HTTP 500" in service_entry(body, "ogx")["detail"]


@respx.mock
def test_status_mlflow_probes_the_mlflow_health_path(client):
    # The RHOAI platform MLflow 404s at the tracking URL root; only
    # <base>/mlflow/health answers 200. The probe must use the health path
    # (a root mock returning 404 proves the root is not what was probed).
    client.app.state.settings.mlflow_base_url = "http://mlflow-test:8443"
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.get("http://mlflow-test:8443/mlflow/health").mock(return_value=Response(200))
    respx.get("http://mlflow-test:8443/").mock(return_value=Response(404))

    body = client.get("/api/status").json()

    mlflow = service_entry(body, "mlflow")
    assert mlflow["status"] == "up"
    assert mlflow["detail"] == "HTTP 200"
    assert "mlflow" not in body["unavailable"]


@respx.mock
def test_status_mlflow_404_is_down(client):
    # Regression: a 404 from a health endpoint must read as down, not up.
    client.app.state.settings.mlflow_base_url = "http://mlflow-test:8443"
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.get("http://mlflow-test:8443/mlflow/health").mock(return_value=Response(404))

    body = client.get("/api/status").json()

    mlflow = service_entry(body, "mlflow")
    assert mlflow["status"] == "down"
    assert "HTTP 404" in mlflow["detail"]
    assert "mlflow" in body["unavailable"]


@respx.mock
def test_status_mlflow_unconfigured_is_unknown(client):
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)

    body = client.get("/api/status").json()

    mlflow = service_entry(body, "mlflow")
    assert mlflow["status"] == "unknown"
    assert mlflow["detail"] == "not configured"
    assert "mlflow" not in body["unavailable"]


@respx.mock
def test_status_probes_guardrails_when_enabled(client):
    # The status probe uses the canary check (POST /v1/checks), not bare
    # liveness: /healthz stays green while every check fails.
    client.app.state.settings.guardrails_enabled = True
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.post("http://guardrails:8000/v1/checks").mock(
        return_value=Response(200, json={"status": "passed"})
    )

    body = client.get("/api/status").json()

    guardrails = service_entry(body, "guardrails")
    assert guardrails["status"] == "up"
    assert guardrails["detail"] == "canary check passed"
    assert "guardrails" not in body["unavailable"]


@respx.mock
def test_status_reports_guardrails_down_as_degraded(client):
    client.app.state.settings.guardrails_enabled = True
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.post("http://guardrails:8000/v1/checks").mock(side_effect=httpx.ConnectError("refused"))

    body = client.get("/api/status").json()

    guardrails = service_entry(body, "guardrails")
    assert guardrails["status"] == "down"
    # The failure cause is surfaced, not just "canary check failed".
    assert "refused" in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_reports_guardrails_down_when_canary_rejected(client):
    # Unknown config id: /healthz would answer 200, but every check 422s —
    # the canary-based probe must read that as down.
    client.app.state.settings.guardrails_enabled = True
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.post("http://guardrails:8000/v1/checks").mock(
        return_value=Response(422, json={"detail": "config not found"})
    )

    body = client.get("/api/status").json()

    guardrails = service_entry(body, "guardrails")
    assert guardrails["status"] == "down"
    # Unreachable vs server error must be distinguishable in the UI.
    assert "HTTP 422" in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_names_the_rail_when_canary_blocked(client):
    # A canary that gets BLOCKED means the rails are misconfigured — the
    # probe must say which rail fired, not just "failed".
    client.app.state.settings.guardrails_enabled = True
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.post("http://guardrails:8000/v1/checks").mock(
        return_value=Response(200, json={"status": "blocked", "rail": "detect_sensitive_data"})
    )

    body = client.get("/api/status").json()

    guardrails = service_entry(body, "guardrails")
    assert guardrails["status"] == "down"
    assert "detect_sensitive_data" in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_reports_guardrails_down_on_invalid_payload(client):
    # HTTP 200 with a body that is not a check verdict: the fourth
    # healthy() cause. A ValueError escaping here would turn /api/status
    # into a 500 instead of a "down" entry.
    client.app.state.settings.guardrails_enabled = True
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.post("http://guardrails:8000/v1/checks").mock(
        return_value=Response(200, json={"unexpected": "shape"})
    )

    body = client.get("/api/status").json()

    guardrails = service_entry(body, "guardrails")
    assert guardrails["status"] == "down"
    assert "invalid" in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_reports_guardrails_down_on_non_string_rail(client):
    # APPENG-7113: a blocked verdict whose rail is unhashable (e.g. a
    # list) used to raise TypeError from the categories dict construction
    # — not a ValueError, so it escaped the fail-closed wrapping in
    # check_text() and turned /api/status into a 500 via asyncio.gather.
    # The rail must be type-validated into the same "invalid payload →
    # down entry" envelope.
    client.app.state.settings.guardrails_enabled = True
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.post("http://guardrails:8000/v1/checks").mock(
        return_value=Response(200, json={"status": "blocked", "rail": ["detect_sensitive_data"]})
    )

    body = client.get("/api/status").json()

    guardrails = service_entry(body, "guardrails")
    assert guardrails["status"] == "down"
    assert "invalid" in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_reports_guardrails_down_on_unrecognized_status(client):
    # APPENG-7132: a canary answering a status outside the documented
    # passed/modified/blocked set (e.g. "error" from a failed rail
    # execution) means the verdict cannot be trusted. Treating it as
    # "passed" would report guardrails up while content streams
    # unmoderated, so the unknown status must land in the same "invalid
    # payload → down entry" envelope — with the offending value named.
    client.app.state.settings.guardrails_enabled = True
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)
    respx.post("http://guardrails:8000/v1/checks").mock(
        return_value=Response(200, json={"status": "error"})
    )

    body = client.get("/api/status").json()

    guardrails = service_entry(body, "guardrails")
    assert guardrails["status"] == "down"
    assert "unknown status 'error'" in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_vector_store_down_when_not_seeded(client):
    client.app.state.settings.ogx_vector_store_id = ""
    respx.get("http://ogx-test:8321/v1/vector_stores").mock(
        return_value=Response(200, json={"data": [], "has_more": False})
    )
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)

    body = client.get("/api/status").json()

    vector_store = service_entry(body, "vector-store")
    assert vector_store["status"] == "down"
    assert "seed" in vector_store["detail"]
