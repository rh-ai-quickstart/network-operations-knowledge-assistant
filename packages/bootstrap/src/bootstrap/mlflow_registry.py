"""Register staged models in the RHOAI platform MLflow registry (stdlib only).

The platform MLflow is operator-managed with ``--app-name=kubernetes-auth``
and ``--workspace-store-uri=kubernetes://``, which shapes the client
protocol (all verified against the live service):

- auth: ``Authorization: Bearer <service-account JWT>`` — the pod's own
  SA token by default (``mlflow-client``, bound to the
  ``mlflow-operator-mlflow-edit`` ClusterRole), or ``MLFLOW_TRACKING_TOKEN``
- workspace: ``X-MLFLOW-WORKSPACE: <namespace>`` header on every request
  (workspaces map to Kubernetes namespaces; there is no default)
- URL: the tracking URL plus the ``/mlflow`` static prefix
- TLS: the service CA is loaded per-connection from ``MLFLOW_CA_FILE``
  (NOT via SSL_CERT_FILE — that env var replaces the process-wide CA
  bundle and breaks external HTTPS such as the HuggingFace download)
- idempotency: the ClusterRole grants create/update/delete on
  registeredmodels but no read verbs, so repeats are detected by
  tolerating ``RESOURCE_ALREADY_EXISTS`` from registered-models/create
  (the RHOAI server does not expose the delete endpoint).

Reads (``resolve_model_version``), verified against the live service:

- the only exposed read surface is ``GET model-versions/search`` —
  ``POST`` search and most other read endpoints return 404
  ENDPOINT_NOT_FOUND
- the ``name`` query parameter is ignored: every version in the
  workspace comes back and must be filtered client-side
- results are permission-filtered, not 403-guarded: without a Role
  granting ``get``/``list`` on ``registeredmodels.mlflow.kubeflow.org``
  in the workspace namespace (see chart mlflow-rbac.yaml) the endpoint
  silently returns an empty list
"""

import json
import logging
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

SA_TOKEN_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
MLFLOW_STATIC_PREFIX = "/mlflow"
REGISTERED_MODELS_CREATE = "/api/2.0/mlflow/registered-models/create"
MODEL_VERSIONS_CREATE = "/api/2.0/mlflow/model-versions/create"
MODEL_VERSIONS_SEARCH = "/api/2.0/mlflow/model-versions/search"
REQUEST_TIMEOUT_SECONDS = 30.0
MLFLOW_CA_FILE_ENV = "MLFLOW_CA_FILE"


class MlflowRegistryError(Exception):
    """MLflow registry request failed (non-2xx beyond tolerated, or transport)."""


def register_model_version(
    name: str,
    source: str,
    tracking_uri: str | None = None,
    token: str | None = None,
    workspace: str | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Ensure registered model ``name`` exists and add a version at ``source``.

    Returns the created version number. The registered model itself may
    already exist (tolerated); each call creates a new version — callers
    only invoke this for a genuinely new snapshot copy. ``tags`` become
    MLflow version tags (lineage metadata for tuned checkpoints).
    """
    tracking_uri, token, workspace = _connection(tracking_uri, token, workspace)

    _post(
        tracking_uri,
        token,
        workspace,
        REGISTERED_MODELS_CREATE,
        {"name": name},
        tolerated_codes=("RESOURCE_ALREADY_EXISTS",),
    )
    version_body: dict = {"name": name, "source": source}
    if tags:
        # MLflow's REST API requires tags as a [{"key": ..., "value": ...}]
        # array; a plain dict is rejected with HTTP 400.
        version_body["tags"] = [{"key": key, "value": value} for key, value in tags.items()]
    response = _post(tracking_uri, token, workspace, MODEL_VERSIONS_CREATE, version_body)
    version = response["model_version"]["version"]
    logger.info("MLflow model %s version %s registered (source %s)", name, version, source)
    return version


def resolve_model_version(
    name: str,
    tracking_uri: str | None = None,
    token: str | None = None,
    workspace: str | None = None,
) -> dict | None:
    """Return the highest-numbered version of registered model ``name``.

    The returned dict is the MLflow model-version body (``source`` holds
    the artifact URI, e.g. ``s3://bucket/models/x.gguf``), or None when
    the model is not registered in this workspace. See the module
    docstring for the platform read-path quirks (GET-only search,
    client-side name filter, permission-filtered results).
    """
    tracking_uri, token, workspace = _connection(tracking_uri, token, workspace)

    all_versions = _search_model_versions(tracking_uri, token, workspace)
    versions = [v for v in all_versions if v.get("name") == name]
    # Total vs matched distinguishes a readable registry that merely
    # lacks this model (N/0 — registering is correct) from an ambiguous
    # 0/0, which _search_model_versions escalates to warning (a
    # permission-filtered read and a genuinely empty workspace produce
    # the same counts; see the module docstring).
    if all_versions:
        logger.info(
            "model-versions search: %d versions in the workspace, %d matching %r",
            len(all_versions),
            len(versions),
            name,
        )
    if not versions:
        return None
    return max(versions, key=lambda version: int(version["version"]))


def find_model_version(
    name: str,
    source: str,
    tracking_uri: str | None = None,
    token: str | None = None,
    workspace: str | None = None,
) -> dict | None:
    """Return the version of registered model ``name`` at ``source``, if any.

    The idempotency probe for re-registration: a caller re-running a
    promote over an already-staged snapshot uses this to tell "registered
    already" (skip) from "registration never happened" (create the
    version). See the module docstring for the read-path quirks; an
    unreadable-but-permission-filtered workspace yields None, not an
    error. Returns the MLflow model-version body, or None.
    """
    tracking_uri, token, workspace = _connection(tracking_uri, token, workspace)

    for version in _search_model_versions(tracking_uri, token, workspace):
        if version.get("name") == name and version.get("source") == source:
            return version
    return None


def _search_model_versions(tracking_uri: str, token: str, workspace: str) -> list[dict]:
    """Every model version in the workspace (name filtering is client-side).

    An empty result is the RBAC-drift signature the module docstring
    documents — reads are permission-filtered, not 403-guarded, so a
    workspace with no read Role is indistinguishable from a genuinely
    empty one. Escalated to warning so it is not lost in hook noise.
    """
    response = _request("GET", tracking_uri, token, workspace, MODEL_VERSIONS_SEARCH)
    versions = response.get("model_versions", [])
    if not versions:
        logger.warning(
            "model-versions search: 0 versions in the workspace "
            "(read RBAC missing or registry empty — indistinguishable here)"
        )
    return versions


def _connection(
    tracking_uri: str | None, token: str | None, workspace: str | None
) -> tuple[str, str, str]:
    """Resolve ``(base_url, token, workspace)`` from args or env, validating."""
    tracking_uri = (tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "")).rstrip("/")
    workspace = workspace or os.environ.get("MLFLOW_WORKSPACE", "")
    token = token or _load_token()
    if not (tracking_uri and workspace and token):
        raise MlflowRegistryError(
            "MLFLOW_TRACKING_URI, MLFLOW_WORKSPACE and a token (SA file or "
            "MLFLOW_TRACKING_TOKEN) are all required"
        )
    return tracking_uri, token, workspace


def _load_token() -> str:
    token = os.environ.get("MLFLOW_TRACKING_TOKEN", "")
    if token:
        return token
    if SA_TOKEN_FILE.is_file():
        return SA_TOKEN_FILE.read_text().strip()
    return ""


def _post(
    base_url: str,
    token: str,
    workspace: str,
    path: str,
    body: dict,
    tolerated_codes: tuple[str, ...] = (),
) -> dict:
    return _request("POST", base_url, token, workspace, path, body, tolerated_codes)


def _request(
    method: str,
    base_url: str,
    token: str,
    workspace: str,
    path: str,
    body: dict | None = None,
    tolerated_codes: tuple[str, ...] = (),
) -> dict:
    if not base_url.endswith(MLFLOW_STATIC_PREFIX):
        base_url += MLFLOW_STATIC_PREFIX
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base_url + path, data=data, method=method)
    request.add_header("Authorization", f"Bearer {token}")
    request.add_header("X-MLFLOW-WORKSPACE", workspace)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(
            request, timeout=REQUEST_TIMEOUT_SECONDS, context=_ssl_context()
        ) as response:
            payload = response.read()
    except urllib.error.HTTPError as error:
        code = _error_code(error)
        if code in tolerated_codes:
            return {}
        raise MlflowRegistryError(f"MLflow {path} failed: HTTP {error.code} {code}") from error
    except urllib.error.URLError as error:
        raise MlflowRegistryError(f"MLflow unreachable for {path}: {error.reason}") from error
    return json.loads(payload) if payload else {}


def _ssl_context() -> ssl.SSLContext | None:
    """SSL context for the in-cluster platform MLflow, or None (default).

    The context is built per-connection from MLFLOW_CA_FILE because the
    serving CA only signs cluster-internal services; exporting it via
    SSL_CERT_FILE would poison every other TLS client in the process.
    """
    ca_file = os.environ.get(MLFLOW_CA_FILE_ENV, "")
    if not ca_file:
        return None
    return ssl.create_default_context(cafile=ca_file)


def _error_code(error: urllib.error.HTTPError) -> str:
    """Error code from either error shape (OSS top-level, platform nested)."""
    try:
        payload = json.loads(error.read())
    except (ValueError, OSError):
        return ""
    return payload.get("error_code") or payload.get("error", {}).get("code", "")
