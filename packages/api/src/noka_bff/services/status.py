"""Live dependency probes for the services-status view (GET /api/status).

Each probe reports one of: ``up`` (answered, HTTP < 400), ``down``
(unreachable or HTTP >= 400), or ``unknown`` (not configured). Probes run in
parallel with a short timeout so a slow dependency cannot stall the UI.
"""

import asyncio
import time

import httpx
from common.mlflow import MLFLOW_STATIC_PREFIX

STATUS_OK = "ok"
STATUS_DEGRADED = "degraded"
STATUS_UP = "up"
STATUS_DOWN = "down"
STATUS_UNKNOWN = "unknown"

SERVICE_BFF = "bff"
SERVICE_OGX = "ogx"
SERVICE_MODEL = "model"
SERVICE_VECTOR_STORE = "vector-store"
SERVICE_S4 = "s4"
SERVICE_MLFLOW = "mlflow"
SERVICE_GUARDRAILS = "guardrails"

# The RHOAI platform MLflow serves nothing at the tracking URL root (404);
# everything lives under the /mlflow static prefix, including /health.
MLFLOW_HEALTH_PATH = f"{MLFLOW_STATIC_PREFIX}/health"

# A health endpoint answering 4xx is not healthy (wrong path or lost access).
HTTP_UNHEALTHY_THRESHOLD = 400
DETAIL_MAX_LENGTH = 120


def create_status_client(settings) -> httpx.AsyncClient:
    """Shared probe client for every /api/status call.

    One connection pool instead of a client per request; TLS verification
    follows ``status_tls_verify`` (off by default — cluster-internal
    endpoints serve self-signed certificates and the probe only checks
    reachability).
    """
    return httpx.AsyncClient(
        timeout=settings.status_timeout_seconds,
        verify=settings.status_tls_verify,
        follow_redirects=True,
    )


def _entry(name: str, status: str, latency_ms: int | None = None, detail: str = "") -> dict:
    return {
        "name": name,
        "status": status,
        "latency_ms": latency_ms,
        "detail": detail[:DETAIL_MAX_LENGTH],
    }


def _unknown(name: str) -> dict:
    return _entry(name, STATUS_UNKNOWN, detail="not configured")


async def probe_http(client: httpx.AsyncClient, name: str, url: str | None) -> dict:
    """Probe one HTTP health endpoint; None URL -> unknown."""
    if not url:
        return _unknown(name)
    started = time.monotonic()
    try:
        response = await client.get(url)
    except httpx.HTTPError as error:
        return _entry(name, STATUS_DOWN, detail=str(error))
    latency_ms = round((time.monotonic() - started) * 1000)
    if response.status_code >= HTTP_UNHEALTHY_THRESHOLD:
        return _entry(name, STATUS_DOWN, latency_ms, f"HTTP {response.status_code}")
    return _entry(name, STATUS_UP, latency_ms, f"HTTP {response.status_code}")


async def _probe_vector_store(ogx, store_name: str) -> dict:
    if await ogx.vector_store_ready():
        return _entry(SERVICE_VECTOR_STORE, STATUS_UP, detail=f"store '{store_name}' exists")
    return _entry(SERVICE_VECTOR_STORE, STATUS_DOWN, detail="not found — seed job not finished?")


async def _probe_guardrails(settings, guardrails) -> dict:
    """Probe guardrails via the canary check, not bare liveness.

    ``/healthz`` stays green while every check fails (unknown config id,
    rails mismatch), which would report "up" on a broken deployment —
    the same canary the chat gate uses decides this probe.
    """
    if not settings.guardrails_enabled or guardrails is None:
        return _unknown(SERVICE_GUARDRAILS)
    started = time.monotonic()
    healthy, reason = await guardrails.healthy()
    latency_ms = round((time.monotonic() - started) * 1000)
    if healthy:
        return _entry(SERVICE_GUARDRAILS, STATUS_UP, latency_ms, "canary check passed")
    return _entry(SERVICE_GUARDRAILS, STATUS_DOWN, latency_ms, f"canary check failed: {reason}")


async def collect_status(settings, ogx, guardrails, client) -> dict:
    """Probe every configured dependency in parallel and summarize.

    ``client`` is the app-lifetime shared probe client (see
    ``create_status_client``) — the caller owns its lifecycle.
    """
    ogx_health_url = f"{settings.ogx_base_url.rstrip('/')}/v1/health"
    mlflow_health_url = (
        f"{settings.mlflow_base_url.rstrip('/')}{MLFLOW_HEALTH_PATH}"
        if settings.mlflow_base_url
        else None
    )
    probes = await asyncio.gather(
        probe_http(client, SERVICE_OGX, ogx_health_url),
        probe_http(client, SERVICE_MODEL, settings.model_health_url),
        probe_http(client, SERVICE_S4, settings.s4_health_url),
        probe_http(client, SERVICE_MLFLOW, mlflow_health_url),
        _probe_guardrails(settings, guardrails),
        _probe_vector_store(ogx, settings.ogx_vector_store_name),
    )
    services = [_entry(SERVICE_BFF, STATUS_UP, detail="responding"), *probes]
    degraded = [service["name"] for service in services if service["status"] == STATUS_DOWN]
    return {
        "status": STATUS_DEGRADED if degraded else STATUS_OK,
        "services": services,
        "unavailable": degraded,
        "checked_at": time.time(),
    }
