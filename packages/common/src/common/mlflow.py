"""Clients for the RHOAI platform MLflow: model registry + eval tracking.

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

Two clients over that one protocol:

* the **model-registry client** (``register_model_version`` /
  ``resolve_model_version`` / ``find_model_version``, stdlib
  ``urllib.request``) used by the bootstrap promote/stage steps:
  - idempotency: the ClusterRole grants create/update/delete on
    registeredmodels but no read verbs, so repeats are detected by
    tolerating ``RESOURCE_ALREADY_EXISTS`` from registered-models/create
    (the RHOAI server does not expose the delete endpoint).
  - reads: the only exposed read surface is ``GET
    model-versions/search`` — ``POST`` search and most other read
    endpoints return 404 ENDPOINT_NOT_FOUND; the ``name`` query
    parameter is ignored (every version in the workspace comes back and
    must be filtered client-side); results are permission-filtered, not
    403-guarded — without a Role granting ``get``/``list`` on
    ``registeredmodels.mlflow.kubeflow.org`` in the workspace namespace
    (see chart mlflow-rbac.yaml) the endpoint silently returns an empty
    list.

* the **tracking/results client** (``MlflowEvalsClient``, ``httpx``)
  used by the repository's eval harness and KFP report publisher.
  The read side (``latest_run_metrics``) fetches the metrics of an
  experiment's latest finished run for the gate; the write side
  (``log_finished_run``) records one finished run of gating metrics for
  the in-cluster eval job; ``register_judges`` registers the judge
  definitions as MLflow scorers. ``transport`` accepts an
  ``httpx.MockTransport`` so the protocol is testable without a server.
"""

import json
import logging
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

SA_TOKEN_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
MLFLOW_STATIC_PREFIX = "/mlflow"
MLFLOW_CA_FILE_ENV = "MLFLOW_CA_FILE"
REQUEST_TIMEOUT_SECONDS = 30.0

# ── model-registry endpoints ─────────────────────────────────────────
REGISTERED_MODELS_CREATE = "/api/2.0/mlflow/registered-models/create"
MODEL_VERSIONS_CREATE = "/api/2.0/mlflow/model-versions/create"
MODEL_VERSIONS_SEARCH = "/api/2.0/mlflow/model-versions/search"

# ── tracking/results endpoints ───────────────────────────────────────
EXPERIMENT_BY_NAME = "/api/2.0/mlflow/experiments/get-by-name"
EXPERIMENT_CREATE = "/api/2.0/mlflow/experiments/create"
SCORERS_LIST = "/api/3.0/mlflow/scorers/list"
SCORERS_REGISTER = "/api/3.0/mlflow/scorers/register"
RUNS_SEARCH = "/api/2.0/mlflow/runs/search"
RUN_CREATE = "/api/2.0/mlflow/runs/create"
RUN_LOG_BATCH = "/api/2.0/mlflow/runs/log-batch"
RUN_UPDATE = "/api/2.0/mlflow/runs/update"
RUN_NAME_TAG = "mlflow.runName"
RESOURCE_DOES_NOT_EXIST = "RESOURCE_DOES_NOT_EXIST"
RESOURCE_ALREADY_EXISTS = "RESOURCE_ALREADY_EXISTS"
MAX_RUNS_PER_SEARCH = 25
FINISHED_RUN_FILTER = "attributes.status = 'FINISHED'"


class MlflowRegistryError(Exception):
    """MLflow registry request failed (non-2xx beyond tolerated, or transport)."""


class MlflowResultsError(Exception):
    """MLflow results request failed (missing experiment/run, non-2xx, transport).

    ``error_code`` carries the MLflow error code for "not found" outcomes —
    parsed from a structured MLflow error response, or synthesized when a
    200 body lacks the expected experiment — so callers can branch on it
    instead of string-matching the message.
    """

    def __init__(self, message: str, error_code: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code


# ── model-registry client (stdlib urllib) ────────────────────────────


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

    Search pages are followed via ``next_page_token`` until exhausted —
    a workspace with more versions than one page holds would otherwise
    silently truncate the client-side name filter (a re-registration
    probe that cannot see its own version duplicates it). An empty
    result is the RBAC-drift signature the module docstring documents —
    reads are permission-filtered, not 403-guarded, so a workspace with
    no read Role is indistinguishable from a genuinely empty one.
    Escalated to warning so it is not lost in hook noise.
    """
    versions: list[dict] = []
    params: dict[str, str] | None = None
    while True:
        response = _request(
            "GET", tracking_uri, token, workspace, MODEL_VERSIONS_SEARCH, params=params
        )
        versions.extend(response.get("model_versions", []))
        page_token = response.get("next_page_token")
        if not page_token:
            break
        params = {"page_token": page_token}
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


def _post(
    base_url: str,
    token: str,
    workspace: str,
    path: str,
    body: dict,
    tolerated_codes: tuple[str, ...] = (),
) -> dict:
    return _request("POST", base_url, token, workspace, path, body, tolerated_codes=tolerated_codes)


def _request(
    method: str,
    base_url: str,
    token: str,
    workspace: str,
    path: str,
    body: dict | None = None,
    tolerated_codes: tuple[str, ...] = (),
    params: dict[str, str] | None = None,
) -> dict:
    if not base_url.endswith(MLFLOW_STATIC_PREFIX):
        base_url += MLFLOW_STATIC_PREFIX
    url = base_url + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", f"Bearer {token}")
    request.add_header("X-MLFLOW-WORKSPACE", workspace)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(
            request, timeout=REQUEST_TIMEOUT_SECONDS, context=_ssl_context_from_env()
        ) as response:
            payload = response.read()
    except urllib.error.HTTPError as error:
        code = _error_code_from_http_error(error)
        if code in tolerated_codes:
            return {}
        raise MlflowRegistryError(f"MLflow {path} failed: HTTP {error.code} {code}") from error
    except urllib.error.URLError as error:
        raise MlflowRegistryError(f"MLflow unreachable for {path}: {error.reason}") from error
    return json.loads(payload) if payload else {}


def _ssl_context_from_env() -> ssl.SSLContext | None:
    """SSL context for the in-cluster platform MLflow, or None (default).

    The context is built per-connection from MLFLOW_CA_FILE because the
    serving CA only signs cluster-internal services; exporting it via
    SSL_CERT_FILE would poison every other TLS client in the process.
    """
    ca_file = os.environ.get(MLFLOW_CA_FILE_ENV, "")
    if not ca_file:
        return None
    return ssl.create_default_context(cafile=ca_file)


def _error_code_from_http_error(error: urllib.error.HTTPError) -> str:
    """Error code from either error shape (OSS top-level, platform nested)."""
    try:
        payload = json.loads(error.read())
    except (ValueError, OSError):
        return ""
    return payload.get("error_code") or payload.get("error", {}).get("code", "")


# ── tracking/results client (httpx) ──────────────────────────────────


class MlflowEvalsClient:
    """Minimal synchronous client for the tracking endpoints the gate needs."""

    def __init__(
        self,
        base_url: str,
        workspace: str,
        token: str | None = None,
        ca_file: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        if not self._base_url.endswith(MLFLOW_STATIC_PREFIX):
            self._base_url += MLFLOW_STATIC_PREFIX
        self._workspace = workspace
        self._token = token or _load_token()
        self._client = httpx.Client(
            timeout=REQUEST_TIMEOUT_SECONDS,
            transport=transport,
            verify=_ssl_context(ca_file),
        )

    def close(self) -> None:
        """Close the underlying HTTP client (also a context manager)."""
        self._client.close()

    def __enter__(self) -> "MlflowEvalsClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def latest_run_metrics(
        self, experiment_name: str, run_name: str | None = None
    ) -> dict[str, float]:
        r"""Metrics of the most recent FINISHED run in ``experiment_name``.

        The deployed eval Job creates a fresh run per evaluation. The search asks the
        server for FINISHED runs only, ordered by start time (descending),
        so a crashed latest attempt does not shadow the last good result
        and the result window cannot be filled with non-finished runs.

        ``run_name`` pins the read to the run tagged with that name (the
        in-cluster eval job tags its run ``evals-<runId>`` and gates on
        exactly that run) so it never scores another job's concurrent
        FINISHED run in the same experiment. The name filter is applied client-side: the
        server-side ``tags.\`mlflow.runName\`` filter string is not
        portable across MLflow fronts, but run tags come back in every
        search response. Search pages are followed (``next_page_token``)
        until exhausted, so a named run buried under newer finished runs
        is still found.
        """
        experiment_id = self._experiment_id(experiment_name)
        # The run-name filter is client-side, so every page must be walked:
        # a named run older than one page (25 newer finished runs) must
        # still be found.
        page_token: str | None = None
        while True:
            json_body: dict = {
                "experiment_ids": [experiment_id],
                "max_results": MAX_RUNS_PER_SEARCH,
                "filter": FINISHED_RUN_FILTER,
                "order_by": ["attributes.start_time DESC"],
            }
            if page_token:
                json_body["page_token"] = page_token
            response = self._request("POST", RUNS_SEARCH, json_body=json_body)
            for run in response.get("runs", []):
                if run.get("info", {}).get("status") != "FINISHED":
                    continue
                if run_name is not None and _run_name_of(run) != run_name:
                    continue
                return _metrics_by_name(run)
            page_token = response.get("next_page_token")
            if not page_token:
                break
        if run_name is not None:
            raise MlflowResultsError(
                f"no finished run named {run_name!r} in experiment {experiment_name!r}"
            )
        raise MlflowResultsError(f"no finished run in experiment {experiment_name!r}")

    def _experiment_id(self, experiment_name: str) -> str:
        # get-by-name is a GET-only route in MLflow; POST fails with 405.
        response = self._request(
            "GET", EXPERIMENT_BY_NAME, params={"experiment_name": experiment_name}
        )
        experiment = response.get("experiment") or {}
        experiment_id = experiment.get("experiment_id")
        if not experiment_id:
            # Some MLflow fronts normalize 404s into 200 + empty body;
            # carry the error code so the create path stays reachable.
            raise MlflowResultsError(
                f"MLflow experiment not found: {experiment_name!r}",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return experiment_id

    def log_finished_run(
        self,
        experiment_name: str,
        metrics: dict[str, float],
        run_name: str | None = None,
        *,
        run_tags: dict[str, str] | None = None,
    ) -> str:
        """Record one FINISHED run of ``metrics``; return its run id.

        The in-cluster eval job logs
        its gating metrics (lm-eval task accuracies + RAGAS scores) as a
        single finished run, which ``latest_run_metrics`` — and therefore
        the promotion gate — then reads back. The run is marked FINISHED
        only after the metrics are logged, so a crash mid-log leaves a
        RUNNING run that the read side's FINISHED filter skips.
        """
        experiment_id = self._get_or_create_experiment(experiment_name)
        timestamp_ms = int(time.time() * 1000)
        tags = [{"key": key, "value": value} for key, value in (run_tags or {}).items()]
        if run_name:
            tags.append({"key": RUN_NAME_TAG, "value": run_name})
        created = self._request(
            "POST",
            RUN_CREATE,
            json_body={"experiment_id": experiment_id, "start_time": timestamp_ms, "tags": tags},
        )
        run = created.get("run") or {}
        info = run.get("info") or {}
        run_id = info.get("run_id")
        if not run_id:
            raise MlflowResultsError(f"MLflow {RUN_CREATE} returned no run_id: {created}")
        self._request(
            "POST",
            RUN_LOG_BATCH,
            json_body={
                "run_id": run_id,
                "metrics": [
                    {"key": key, "value": value, "timestamp": timestamp_ms, "step": 0}
                    for key, value in metrics.items()
                ],
            },
        )
        self._request("POST", RUN_UPDATE, json_body={"run_id": run_id, "status": "FINISHED"})
        return run_id

    def register_judges(self, experiment_name: str, judges: dict[str, dict]) -> None:
        """Register the current judge definitions, reusing unchanged versions."""
        experiment_id = self._get_or_create_experiment(experiment_name)
        response = self._request("GET", SCORERS_LIST, params={"experiment_id": experiment_id})
        registered = {}
        for scorer in response.get("scorers", []):
            name = scorer.get("scorer_name")
            if name not in judges:
                continue
            registered[name] = json.loads(scorer.get("serialized_scorer"))
        for name, definition in judges.items():
            if registered.get(name) == definition:
                continue
            self._request(
                "POST",
                SCORERS_REGISTER,
                json_body={
                    "experiment_id": experiment_id,
                    "name": name,
                    "serialized_scorer": json.dumps(definition),
                },
            )

    def _get_or_create_experiment(self, experiment_name: str) -> str:
        try:
            return self._experiment_id(experiment_name)
        except MlflowResultsError as error:
            if error.error_code != RESOURCE_DOES_NOT_EXIST:
                raise
        try:
            response = self._request("POST", EXPERIMENT_CREATE, json_body={"name": experiment_name})
        except MlflowResultsError as error:
            # Concurrent first writers race: the create loser gets
            # RESOURCE_ALREADY_EXISTS; one lookup retry resolves it.
            if error.error_code != RESOURCE_ALREADY_EXISTS:
                raise
            try:
                return self._experiment_id(experiment_name)
            except MlflowResultsError as retry_error:
                if retry_error.error_code != RESOURCE_DOES_NOT_EXIST:
                    raise
                # MLflow reserves soft-deleted experiment names: lookup says
                # free, create says taken, retry lookup 404s again.
                raise MlflowResultsError(
                    f"MLflow experiment {experiment_name!r} cannot be created or "
                    "found: the name is likely held by a soft-deleted experiment "
                    "(create fails RESOURCE_ALREADY_EXISTS, lookup "
                    "RESOURCE_DOES_NOT_EXIST) — restore the experiment or log "
                    "under a new name",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                ) from retry_error
        experiment_id = response.get("experiment_id")
        if not experiment_id:
            raise MlflowResultsError(f"MLflow experiment create returned no id: {response}")
        return experiment_id

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        params: dict | None = None,
    ) -> dict:
        try:
            request = httpx.Request(
                method, f"{self._base_url}{path}", json=json_body, params=params
            )
            request.headers["Authorization"] = f"Bearer {self._token}"
            request.headers["X-MLFLOW-WORKSPACE"] = self._workspace
            response = self._client.send(request)
        except httpx.TransportError as error:
            raise MlflowResultsError(f"MLflow {path} request failed: {error}") from error
        except httpx.InvalidURL as error:
            # InvalidURL is raised at Request construction and is not a
            # TransportError; without this catch it escapes the error contract.
            raise MlflowResultsError(
                f"MLflow {path} has a malformed URL — check MLFLOW_TRACKING_URI: {error}"
            ) from error
        if response.status_code != 200:
            raise MlflowResultsError(
                f"MLflow {path} failed: HTTP {response.status_code} {response.text}",
                error_code=_error_code_from_response(response),
            )
        try:
            return response.json()
        except ValueError as error:
            raise MlflowResultsError(f"MLflow {path} returned a non-JSON body") from error

    @classmethod
    def from_env(cls, transport: httpx.BaseTransport | None = None) -> "MlflowEvalsClient":
        """Client from MLFLOW_TRACKING_URI / MLFLOW_WORKSPACE (both required)."""
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        workspace = os.environ.get("MLFLOW_WORKSPACE", "")
        if not (tracking_uri and workspace):
            raise MlflowResultsError(
                "MLFLOW_TRACKING_URI and MLFLOW_WORKSPACE are both required "
                "to read eval results from MLflow"
            )
        if not _load_token():
            raise MlflowResultsError(
                "a token is required to read eval results from MLflow: set "
                "MLFLOW_TRACKING_TOKEN or run where the service-account token "
                "file is mounted"
            )
        return cls(
            tracking_uri,
            workspace,
            ca_file=os.environ.get(MLFLOW_CA_FILE_ENV) or None,
            transport=transport,
        )


def _run_name_of(run: dict) -> str | None:
    """A run's ``mlflow.runName`` tag value, if set.

    ``runs/search`` returns tags as a list of ``{key, value}`` entries
    under ``data.tags`` (the write side sends the same shape).
    """
    for tag in run.get("data", {}).get("tags", []):
        if tag.get("key") == RUN_NAME_TAG:
            return tag.get("value")
    return None


def _metrics_by_name(run: dict) -> dict[str, float]:
    """Flatten a run's metrics into a name→value dict.

    MLflow's ``runs/search`` REST response returns ``data.metrics`` as a
    list of ``{key, value, …}`` Metric objects (``service.proto``:
    ``repeated Metric metrics``). A metric entry whose ``value`` is
    missing (a proto3-JSON 0.0 can be omitted) or non-numeric is
    rejected here so it lands in the error contract instead of escaping
    later.
    """
    try:
        return {
            metric["key"]: float(metric["value"])
            for metric in run.get("data", {}).get("metrics", [])
        }
    except (KeyError, TypeError, ValueError) as error:
        raise MlflowResultsError(f"malformed metric entry in MLflow run: {error!r}") from error


def _error_code_from_response(response: httpx.Response) -> str | None:
    """MLflow error code from an error response body, if present."""
    try:
        code = response.json().get("error_code")
    except ValueError:
        return None
    return code if isinstance(code, str) else None


def _load_token() -> str:
    token = os.environ.get("MLFLOW_TRACKING_TOKEN", "")
    if token:
        return token
    if SA_TOKEN_FILE.is_file():
        return SA_TOKEN_FILE.read_text().strip()
    return ""


def _ssl_context(ca_file: str | None) -> ssl.SSLContext | str | bool:
    """Verification setting for httpx: a CA-specific context, or default."""
    if not ca_file:
        return True
    return ssl.create_default_context(cafile=ca_file)
