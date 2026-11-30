"""Health and readiness endpoint tests."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tests.conftest import TEST_ENVIRONMENT


def test_health_reports_service_and_version(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "noka-bff"
    assert body["version"]


def test_ready_always_passes_with_informational_checks(client):
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"ogx": True, "model": True, "vector-store": True}


def test_ready_counts_name_configured_store():
    """A store configured by name only (no explicit id) counts too.

    The cluster deployment resolves the store by name — the seed job
    creates it and OGX assigns the id — so /ready must not report
    vector-store as unconfigured there.
    """
    env = {
        "OGX_BASE_URL": "http://ogx-test:8321",
        "OGX_MODEL": "test-model",
        "OGX_VECTOR_STORE_NAME": "noc-corpus",
    }
    with patch.dict("os.environ", env, clear=False):
        import os

        os.environ.pop("OGX_VECTOR_STORE_ID", None)
        from noka_bff import create_app

        app = create_app()
        with TestClient(app) as name_only:
            body = name_only.get("/ready").json()
    assert body["checks"]["vector-store"] is True


def test_app_lifespan_closes_http_clients():
    """The lifespan shutdown hook must release both httpx clients.

    OgxClient and GuardrailsClient each own an httpx.AsyncClient; without
    the hook their connection pools leaked on every app shutdown.
    """
    with patch.dict("os.environ", TEST_ENVIRONMENT, clear=False):
        from noka_bff import create_app

        app = create_app()
    closed = []
    for name in ("ogx", "guardrails"):
        service_client = getattr(app.state, name)
        original_aclose = service_client.aclose

        async def tracked_aclose(original_aclose=original_aclose, name=name):
            closed.append(name)
            await original_aclose()

        service_client.aclose = tracked_aclose

    with TestClient(app):
        pass  # entering/exiting runs the lifespan startup/shutdown

    assert closed == ["ogx", "guardrails"]


def test_app_lifespan_closes_guardrails_when_ogx_close_fails():
    """A failure closing the OGX client must not leak the guardrails pool.

    The shutdown hook wraps ogx.aclose() in try/finally; without it, an
    OGX close error would skip guardrails.aclose() entirely.
    """
    with patch.dict("os.environ", TEST_ENVIRONMENT, clear=False):
        from noka_bff import create_app

        app = create_app()

    async def failing_ogx_aclose():
        raise RuntimeError("ogx pool close failed")

    guardrails_closed = []

    async def tracked_guardrails_aclose():
        guardrails_closed.append(True)

    app.state.ogx.aclose = failing_ogx_aclose
    app.state.guardrails.aclose = tracked_guardrails_aclose

    # The OGX close error propagates out of the lifespan — that is fine,
    # shutdown is already best-effort — but guardrails must still close.
    with pytest.raises(RuntimeError, match="ogx pool close failed"):
        with TestClient(app):
            pass  # exiting runs the lifespan shutdown

    assert guardrails_closed == [True]
