"""MLflow transport for eval results (RHOAI platform MLflow, EvalHub-backed).

RHOAI Evaluation Hub runs the eval legs as in-cluster jobs and logs their
scores as MLflow runs, so the promotion gate can consume platform results
instead of CI-artifact JSON files. This module is that seam's transport:
the read side (``latest_run_metrics``) fetches the metrics of an
experiment's latest finished run for the gate; the write side
(``log_finished_run``) records one finished run of gating metrics for the
in-cluster eval job (``evals.mlflow_log``).

Speaks the same platform-MLflow protocol as the bootstrap registry client
(``bootstrap.mlflow_registry``): ``Authorization: Bearer <SA JWT>`` (from
``MLFLOW_TRACKING_TOKEN``, falling back to the service-account token file),
``X-MLFLOW-WORKSPACE: <namespace>`` on every request, the ``/mlflow``
static prefix on the tracking URL, and a per-connection CA from
``MLFLOW_CA_FILE`` (never ``SSL_CERT_FILE``, which would poison every
other TLS client in the process).

Split from the gate CLI so the MLflow protocol is testable without any
server: ``transport`` accepts an ``httpx.MockTransport``.
"""

import json
import math
import os
import ssl
import time
from pathlib import Path

import httpx

from evals.composite import JUDGE_GATING_METRICS, LM_EVAL_ACC_KEYS, RAGAS_METRICS

SA_TOKEN_FILE = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
MLFLOW_STATIC_PREFIX = "/mlflow"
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
REQUEST_TIMEOUT_SECONDS = 30.0
MAX_RUNS_PER_SEARCH = 25
FINISHED_RUN_FILTER = "attributes.status = 'FINISHED'"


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

        EvalHub creates a fresh run per evaluation; the search asks the
        server for FINISHED runs only, ordered by start time (descending),
        so a crashed latest attempt does not shadow the last good result
        and the result window cannot be filled with non-finished runs.

        ``run_name`` pins the read to the run tagged with that name (the
        in-cluster eval job tags its run ``evals-<runId>`` and gates on
        exactly that run) so a concurrent FINISHED run in the same
        experiment — another operator's job, an EvalHub run — is never
        scored instead. The name filter is applied client-side: the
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
            runs = response.get("runs", [])
            if not isinstance(runs, list):
                raise MlflowResultsError(f"MLflow {RUNS_SEARCH} returned a non-list 'runs' value")
            for run in runs:
                if not isinstance(run, dict):
                    raise MlflowResultsError(
                        f"MLflow {RUNS_SEARCH} returned a non-object run entry: {run!r}"
                    )
                if _run_section(run, "info").get("status") != "FINISHED":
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
        if not isinstance(experiment, dict):
            raise MlflowResultsError(
                f"MLflow {EXPERIMENT_BY_NAME} returned a non-object 'experiment' "
                f"value: {experiment!r}"
            )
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
    ) -> str:
        """Record one FINISHED run of ``metrics``; return its run id.

        The write side of the EvalHub seam: the in-cluster eval job logs
        its gating metrics (lm-eval task accuracies + RAGAS scores) as a
        single finished run, which ``latest_run_metrics`` — and therefore
        the promotion gate — then reads back. The run is marked FINISHED
        only after the metrics are logged, so a crash mid-log leaves a
        RUNNING run that the read side's FINISHED filter skips.
        """
        experiment_id = self._get_or_create_experiment(experiment_name)
        timestamp_ms = int(time.time() * 1000)
        tags = [{"key": RUN_NAME_TAG, "value": run_name}] if run_name else []
        created = self._request(
            "POST",
            RUN_CREATE,
            json_body={"experiment_id": experiment_id, "start_time": timestamp_ms, "tags": tags},
        )
        run = created.get("run") or {}
        if not isinstance(run, dict):
            raise MlflowResultsError(
                f"MLflow {RUN_CREATE} returned a non-object 'run' value: {run!r}"
            )
        info = run.get("info") or {}
        if not isinstance(info, dict):
            raise MlflowResultsError(
                f"MLflow {RUN_CREATE} returned a run whose 'info' is not an object: {info!r}"
            )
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
        scorers = response.get("scorers", [])
        if not isinstance(scorers, list):
            raise MlflowResultsError(
                f"MLflow {SCORERS_LIST} returned a non-list 'scorers' value: {scorers!r}"
            )
        registered = {}
        for scorer in scorers:
            if not isinstance(scorer, dict):
                raise MlflowResultsError(
                    f"MLflow {SCORERS_LIST} returned a non-object scorer entry: {scorer!r}"
                )
            name = scorer.get("scorer_name")
            serialized = scorer.get("serialized_scorer")
            if not isinstance(name, str) or not isinstance(serialized, str):
                raise MlflowResultsError(
                    f"MLflow {SCORERS_LIST} returned a scorer entry whose "
                    f"'scorer_name'/'serialized_scorer' are not strings: {scorer!r}"
                )
            if name not in judges:
                continue
            try:
                registered[name] = json.loads(serialized)
            except ValueError as error:
                raise MlflowResultsError(
                    f"MLflow {SCORERS_LIST} returned a non-JSON 'serialized_scorer' "
                    f"for scorer {name!r}: {error}"
                ) from error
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
                error_code=_error_code(response),
            )
        try:
            body = response.json()
        except ValueError as error:
            raise MlflowResultsError(f"MLflow {path} returned a non-JSON body") from error
        if not isinstance(body, dict):
            raise MlflowResultsError(f"MLflow {path} returned a non-object JSON body")
        return body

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
            ca_file=os.environ.get("MLFLOW_CA_FILE") or None,
            transport=transport,
        )


def _run_section(run: dict, name: str) -> dict:
    """A run's ``info``/``data`` section, which must be an object when present.

    ``runs/search`` answers each run as ``{info: {...}, data: {...}}``; a
    front returning a non-object section (e.g. ``"info": "FINISHED"`` or
    ``"data": []``) passes the body/list/element guards but dies as
    AttributeError inside the run loop — outside both CLIs' error
    contracts.
    """
    section = run.get(name, {})
    if not isinstance(section, dict):
        raise MlflowResultsError(
            f"MLflow {RUNS_SEARCH} returned a run whose {name!r} is not an object: {section!r}"
        )
    return section


def _run_name_of(run: dict) -> str | None:
    """A run's ``mlflow.runName`` tag value, if set.

    ``runs/search`` returns tags as a list of ``{key, value}`` entries
    under ``data.tags`` (the write side sends the same shape). A non-list
    tags value or a non-dict entry must die as a named MlflowResultsError,
    not an AttributeError/TypeError traceback — this runs for every
    FINISHED run on the ``--run-name`` path before any metric is read.
    """
    tags = _run_section(run, "data").get("tags", [])
    try:
        for tag in tags:
            if tag.get("key") == RUN_NAME_TAG:
                value = tag.get("value")
                return value if isinstance(value, str) else None
    except (AttributeError, TypeError) as error:
        raise MlflowResultsError(f"malformed tag entry in MLflow run: {error!r}") from error
    return None


def _metrics_by_name(run: dict) -> dict[str, float]:
    """Flatten a run's metrics into a name→value dict.

    MLflow's ``runs/search`` REST response returns ``data.metrics`` as a
    list of ``{key, value, …}`` Metric objects (``service.proto``: ``repeated
    Metric metrics``); a plain dict is tolerated as an alternate shape.
    """
    metrics = _run_section(run, "data").get("metrics", [])
    try:
        if isinstance(metrics, dict):
            return {key: float(value) for key, value in metrics.items()}
        return {metric["key"]: float(metric["value"]) for metric in metrics}
    except (KeyError, TypeError, ValueError) as error:
        raise MlflowResultsError(f"malformed metric entry in MLflow run: {error!r}") from error


def gate_inputs_from_metrics(
    metrics: dict[str, float],
    require_judge: bool = True,
    require_composite: bool = True,
) -> tuple[float | None, dict[str, float], dict[str, float] | None]:
    """Split a flat MLflow metric dict into composite-gate inputs.

    Metric names may carry a task/provider prefix (EvalHub jobs log
    ``<prefix>/<metric>``, e.g. ``telecom_qa/acc`` or ``ragas/faithfulness``);
    the bare name after the last ``/`` is what is matched (an unprefixed
    name is its own bare name). MCQ accuracy keeps the file-mode loader's
    semantics:
    each task (prefix) contributes one accuracy — lm-eval key precedence
    (``acc,none`` then ``acc``) applies per task — and the per-task values
    are averaged, so a run mixing both key families counts every task.
    RAGAS metrics with the same bare name from several sources must agree.

    Judge metrics (``judge/correctness``, ``judge/refusal``) are required
    by default: a run without them predates the judge leg and must not
    silently gate as if it had passed it. With ``require_judge=False``
    (the chart's judge toggle off — the eval Job ran without the judge
    step) a run carrying no judge metrics gates composite-only
    (``judge_scores`` is None); partially present gating metrics still
    error. ``judge/contrast`` is carried through when present
    (report-only) — its absence is not an error.

    Composite-leg metrics (MCQ accuracy, RAGAS) are likewise required by
    default. With ``require_composite=False`` (the chart's mcq/ragas
    toggles — a judge-only smoke run) absent legs read back as ``None`` /
    ``{}`` so the caller can gate judge-only; what is present is still
    read and conflicting duplicates still error.

    Non-finite metric values are rejected: bare ``NaN``/``Infinity``
    literals survive JSON parsing (and the ``float()`` in
    ``_metrics_by_name``), NaN fails closed only later and writes an
    invalid-strict-JSON gate report, while Infinity would exit 0 with
    ``passed=True`` on corrupt data.
    """
    for name, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise MlflowResultsError(f"MLflow run metric {name!r} is not finite: {value!r}")
    accuracy = _mcq_accuracy(metrics, required=require_composite)
    ragas_scores = _ragas_scores(metrics, required=require_composite)
    judge_scores = _judge_scores(metrics, required=require_judge)
    return accuracy, ragas_scores, judge_scores


def _mcq_accuracy(metrics: dict[str, float], required: bool = True) -> float | None:
    """Mean MCQ accuracy across tasks, one accuracy per task."""
    per_task: dict[str, tuple[int, float]] = {}
    for name, value in metrics.items():
        task, _, key = name.rpartition("/")
        if key not in LM_EVAL_ACC_KEYS:
            continue
        rank = LM_EVAL_ACC_KEYS.index(key)
        current = per_task.get(task)
        if current is None or rank < current[0]:
            per_task[task] = (rank, value)
    if not per_task:
        if not required:
            return None
        raise MlflowResultsError(
            f"metrics contain no MCQ accuracy (looked for {LM_EVAL_ACC_KEYS}): {sorted(metrics)}"
        )
    return sum(value for _, value in per_task.values()) / len(per_task)


def _ragas_scores(metrics: dict[str, float], required: bool = True) -> dict[str, float]:
    """RAGAS scores by bare metric name; conflicting duplicates are an error."""
    scores: dict[str, float] = {}
    for name, value in metrics.items():
        bare_name = name.rpartition("/")[2]
        if bare_name not in RAGAS_METRICS:
            continue
        if bare_name in scores and scores[bare_name] != value:
            raise MlflowResultsError(
                f"conflicting values for RAGAS metric {bare_name!r}: "
                f"{scores[bare_name]} and {value} (from {name!r})"
            )
        scores[bare_name] = value
    if not scores and required:
        raise MlflowResultsError(
            f"metrics contain no RAGAS scores (looked for {RAGAS_METRICS}): {sorted(metrics)}"
        )
    return scores


def _judge_scores(metrics: dict[str, float], required: bool = True) -> dict[str, float] | None:
    """Gating judge scores by bare metric name; missing gating metrics are an error.

    Same bare-name matching and conflicting-duplicate rules as the RAGAS
    reader, but fail-closed on missing gating metrics: a run lacking
    ``judge/correctness`` or ``judge/refusal`` was logged by a pre-judge
    (or broken) eval job and must not gate as a pass. The one sanctioned
    exception is ``required=False`` — the eval Job's judge toggle was off,
    so a run with no judge metrics at all gates composite-only. Partial
    gating metrics still error even then: half a judge leg is a broken
    run, not a disabled one.
    """
    scores: dict[str, float] = {}
    for name, value in metrics.items():
        bare_name = name.rpartition("/")[2]
        if bare_name not in JUDGE_GATING_METRICS and bare_name != "contrast":
            continue
        if bare_name in scores and scores[bare_name] != value:
            raise MlflowResultsError(
                f"conflicting values for judge metric {bare_name!r}: "
                f"{scores[bare_name]} and {value} (from {name!r})"
            )
        scores[bare_name] = value
    missing = [name for name in JUDGE_GATING_METRICS if name not in scores]
    if not missing:
        return scores
    if required or missing != list(JUDGE_GATING_METRICS):
        raise MlflowResultsError(
            f"metrics contain no judge scores for {missing} — the run predates the "
            "judge leg or the judge step failed (looked for judge/<metric>): "
            f"{sorted(metrics)}"
        )
    return None


def _error_code(response: httpx.Response) -> str | None:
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
