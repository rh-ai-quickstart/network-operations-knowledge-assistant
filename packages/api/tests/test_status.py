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
    # <base>/mlflow/health answers 200.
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
    # The probe uses the canary check, not liveness: /healthz stays green
    # while every check fails.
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
    assert "guardrails connection failed" in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_reports_guardrails_down_when_canary_rejected(client):
    # Unknown config id: /healthz stays 200 while every check 422s.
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
def test_status_reports_a_blocked_canary_without_echoing_the_rail(client):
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
    assert "canary was blocked or modified" in guardrails["detail"]
    assert "detect_sensitive_data" not in guardrails["detail"]
    assert "guardrails" in body["unavailable"]


@respx.mock
def test_status_reports_guardrails_down_on_invalid_payload(client):
    # HTTP 200 with a body that is not a check verdict must read as
    # down, not a 500.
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
    assert "unknown status" in guardrails["detail"]
    assert "'error'" not in guardrails["detail"]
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


@respx.mock
def test_status_does_not_create_a_client_per_request(client, monkeypatch):
    # The probe client is created once at app startup and shared; a new
    # httpx.AsyncClient per /api/status call would churn connections.
    import noka_bff.services.status as status_module

    def fail(*args, **kwargs):
        raise AssertionError("collect_status must not create its own client")

    monkeypatch.setattr(status_module.httpx, "AsyncClient", fail)
    mock_up(OGX_HEALTH_URL)
    mock_up(MODEL_HEALTH_URL)
    mock_up(S4_HEALTH_URL)

    response = client.get("/api/status")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@respx.mock
def test_status_client_is_shared_across_requests_and_closed_on_shutdown():
    # One connection pool for every /api/status call, closed when the app
    # shuts down.
    from unittest.mock import patch

    import noka_bff
    from fastapi.testclient import TestClient

    from tests.conftest import TEST_ENVIRONMENT

    with patch.dict("os.environ", TEST_ENVIRONMENT, clear=False):
        app = noka_bff.create_app()
    with TestClient(app) as test_client:
        mock_up(OGX_HEALTH_URL)
        mock_up(MODEL_HEALTH_URL)
        mock_up(S4_HEALTH_URL)
        assert test_client.get("/api/status").status_code == 200
        assert test_client.get("/api/status").status_code == 200
    assert app.state.status_client.is_closed


def test_create_status_client_propagates_tls_verification(monkeypatch):
    from types import SimpleNamespace

    import noka_bff.services.status as status_module
    from noka_bff.services.status import create_status_client

    captured: dict = {}

    class RecordingAsyncClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(status_module.httpx, "AsyncClient", RecordingAsyncClient)

    create_status_client(SimpleNamespace(status_timeout_seconds=5.0, status_tls_verify=True))
    assert captured["verify"] is True

    create_status_client(SimpleNamespace(status_timeout_seconds=5.0, status_tls_verify=False))
    assert captured["verify"] is False


def test_status_tls_verify_is_configurable_via_env():
    from unittest.mock import patch

    from noka_bff.config import Settings

    with patch.dict("os.environ", {"STATUS_TLS_VERIFY": "true"}):
        assert Settings().status_tls_verify is True
