"""Read eval results from the RHOAI platform MLflow (EvalHub-backed).

RHOAI Evaluation Hub runs the eval legs as in-cluster jobs and logs their
scores as MLflow runs, so the promotion gate can consume platform results
instead of CI-artifact JSON files. This module is the read side of that
seam: given an experiment name, fetch the metrics of its latest finished
run.

Speaks the same platform-MLflow protocol as the bootstrap registry client
(``bootstrap.mlflow_registry``): ``Authorization: Bearer <SA JWT>``,
``X-MLFLOW-WORKSPACE: <namespace>`` on every request, the ``/mlflow``
static prefix on the tracking URL, and a per-connection CA from
``MLFLOW_CA_FILE`` (never ``SSL_CERT_FILE``, which would poison every
other TLS client in the process).

Split from the gate CLI so the MLflow protocol is testable without any
server: ``transport`` accepts an ``httpx.MockTransport``.
"""

import os
import ssl
from pathlib import Path

import httpx

from evals.composite import LM_EVAL_ACC_KEYS, RAGAS_METRICS

SA_TOKEN_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
MLFLOW_STATIC_PREFIX = "/mlflow"
EXPERIMENT_BY_NAME = "/api/2.0/mlflow/experiments/get-by-name"
RUNS_SEARCH = "/api/2.0/mlflow/runs/search"
REQUEST_TIMEOUT_SECONDS = 30.0
MAX_RUNS_PER_SEARCH = 25


class MlflowResultsError(Exception):
    """MLflow results request failed (missing experiment/run, non-2xx, transport)."""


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

    def latest_run_metrics(self, experiment_name: str) -> dict[str, float]:
        """Metrics of the most recent FINISHED run in ``experiment_name``.

        EvalHub creates a fresh run per evaluation; runs are ordered by
        start time (descending) and the first finished one wins, so a
        crashed latest attempt does not shadow the last good result.
        """
        experiment_id = self._experiment_id(experiment_name)
        response = self._post(
            RUNS_SEARCH,
            {
                "experiment_ids": [experiment_id],
                "max_results": MAX_RUNS_PER_SEARCH,
                "order_by": ["attributes.start_time DESC"],
            },
        )
        for run in response.get("runs", []):
            if run.get("info", {}).get("status") == "FINISHED":
                metrics = run.get("data", {}).get("metrics", {})
                return {key: float(value) for key, value in metrics.items()}
        raise MlflowResultsError(f"no finished run in experiment {experiment_name!r}")

    def _experiment_id(self, experiment_name: str) -> str:
        response = self._post(EXPERIMENT_BY_NAME, {"experiment_name": experiment_name})
        experiment = response.get("experiment") or {}
        experiment_id = experiment.get("experiment_id")
        if not experiment_id:
            raise MlflowResultsError(f"MLflow experiment not found: {experiment_name!r}")
        return experiment_id

    def _post(self, path: str, body: dict) -> dict:
        request = httpx.Request("POST", f"{self._base_url}{path}", json=body)
        request.headers["Authorization"] = f"Bearer {self._token}"
        request.headers["X-MLFLOW-WORKSPACE"] = self._workspace
        response = self._client.send(request)
        if response.status_code != 200:
            raise MlflowResultsError(
                f"MLflow {path} failed: HTTP {response.status_code} {response.text}"
            )
        return response.json()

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
        return cls(
            tracking_uri,
            workspace,
            ca_file=os.environ.get("MLFLOW_CA_FILE") or None,
            transport=transport,
        )


def gate_inputs_from_metrics(metrics: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Split a flat MLflow metric dict into composite-gate inputs.

    Metric names may carry a provider/task prefix (EvalHub jobs log
    ``<prefix>/<metric>``, e.g. ``telecom_qa/acc`` or ``ragas/faithfulness``);
    the bare name after the last ``/`` is what is matched, falling back to
    the full name. MCQ accuracy keeps the lm-eval key conventions
    (``acc,none`` then ``acc``), averaged when several tasks report one.
    """
    bare: dict[str, list[float]] = {}
    for name, value in metrics.items():
        bare.setdefault(_bare_name(name), []).append(value)
    accuracy_values: list[float] = []
    for key in LM_EVAL_ACC_KEYS:
        if key in bare:
            accuracy_values = bare[key]
            break
    if not accuracy_values:
        raise MlflowResultsError(
            f"metrics contain no MCQ accuracy (looked for {LM_EVAL_ACC_KEYS}): {sorted(metrics)}"
        )
    accuracy = sum(accuracy_values) / len(accuracy_values)
    ragas_scores = {name: bare[name][0] for name in RAGAS_METRICS if name in bare}
    if not ragas_scores:
        raise MlflowResultsError(
            f"metrics contain no RAGAS scores (looked for {RAGAS_METRICS}): {sorted(metrics)}"
        )
    return accuracy, ragas_scores


def _bare_name(metric_name: str) -> str:
    return metric_name.rsplit("/", 1)[-1]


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
