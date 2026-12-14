"""Build and query the exact fine-tuning pipeline used by make up."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import UUID

import yaml
from kfp_server_api import (
    ApiClient,
    Configuration,
    PipelineServiceApi,
    RunServiceApi,
    V2beta1PipelineVersionReference,
    V2beta1Run,
    V2beta1RuntimeConfig,
)
from kfp_server_api.exceptions import ApiException
from urllib3.exceptions import HTTPError

from noka_pipeline.candidate_gate import GATE_DISPLAY_NAME, GATE_NAME
from noka_pipeline.compile import compile_pipeline, config_from_values
from noka_pipeline.definition import PIPELINE_DISPLAY_NAME

COMPILED_DIGEST_ANNOTATION = "noka.io/compiled-digest"
RUN_RECEIPT_PREFIX = "pipeline-receipts"
S4_RECEIPT_ENV = "NOKA_W04_RECEIPTS_PREFIX"
RECEIPT_NAMES = frozenset({"candidate.json", "gate.json", "promotion.json"})
PROMOTION_PARAMETERS = {
    "dataset_s3_key": "STRING",
    "evaluate_reused_dataset": "BOOLEAN",
    "corpus_manifest_uri": "STRING",
    "corpus_manifest_sha256": "STRING",
}
VERSION_DIGEST_LENGTH = 20
MAX_RESOURCE_NAME_LENGTH = 63
PAGE_SIZE = 100
REQUEST_TIMEOUT_SECONDS = 20


class PipelineError(RuntimeError):
    """Pipeline configuration or API failure without raw server content."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class CompiledPipeline:
    pipeline_name: str
    version_name: str
    digest: str
    supports_promotion: bool


@dataclass(frozen=True)
class PipelineVersion:
    pipeline_id: str
    version_id: str | None = None


@dataclass(frozen=True)
class RunTask:
    name: str
    state: str


@dataclass(frozen=True)
class RunStatus:
    state: str
    tasks: tuple[RunTask, ...]
    raw: V2beta1Run


def _publishes_record(pipeline_spec: dict, command_flags: set[str]) -> bool:
    """Check that a record-producing executor has a declared artifact output."""
    executors = pipeline_spec.get("deploymentSpec", {}).get("executors", {})
    for component in pipeline_spec.get("components", {}).values():
        artifacts = component.get("outputDefinitions", {}).get("artifacts")
        container = executors.get(component.get("executorLabel"), {}).get("container", {})
        command = (container.get("command") or []) + (container.get("args") or [])
        if artifacts and all(any(flag in arg for arg in command) for flag in command_flags):
            return True
    return False


def _supports_promotion(pipeline_spec: dict) -> bool:
    params = pipeline_spec["root"].get("inputDefinitions", {}).get("parameters", {})
    if params.get("checkpoint_uri", {}).get("parameterType") == "STRING":
        return _publishes_record(
            pipeline_spec, {"evals.telecom_gate", "--output"}
        ) and _publishes_record(
            pipeline_spec, {"promote-checkpoint", "--require-eval-hub", "--promotion-output"}
        )
    return (
        all(
            params.get(name, {}).get("parameterType") == kind
            for name, kind in PROMOTION_PARAMETERS.items()
        )
        and (
            _publishes_record(pipeline_spec, {"evals.gate_publish", "--comparison-dir", "--output"})
            or _publishes_record(pipeline_spec, {"evals-gate", "--comparison-dir", "--output"})
        )
        and _publishes_record(
            pipeline_spec, {"promote-checkpoint", "--require-comparison", "--promotion-output"}
        )
    )


def _has_receipt_publishers(pipeline_spec: dict) -> bool:
    executors = pipeline_spec.get("deploymentSpec", {}).get("executors", {})
    for task in ("exec-eval-gate", "exec-promote"):
        variables = executors.get(task, {}).get("container", {}).get("env", ())
        if not any(
            env.get("name") == S4_RECEIPT_ENV and env.get("value") == RUN_RECEIPT_PREFIX
            for env in variables
        ):
            return False
    return True


def _version_digest(version_spec: dict, values: dict, release: str, namespace: str) -> str:
    """Hash the compiler output and chart settings that rewrite its IR."""
    version_inputs = {
        "pipeline_spec": {
            name: value for name, value in version_spec.items() if name != "displayName"
        },
        "namespace": namespace,
        "kserve_mode": values["serving"]["kserveDeploymentMode"],
        "service_prefix": release if values["global"].get("prefixedServiceNames") else "",
    }
    canonical = json.dumps(version_inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _compile_documents(values: dict, *, leg: str = "") -> tuple[dict, dict]:
    with TemporaryDirectory() as scratch:
        compile_path = Path(scratch) / "pipeline.yaml"
        try:
            config = config_from_values(values)
            compile_pipeline(config, values, compile_path, gate=leg == "gate", train=leg == "train")
        except SystemExit as error:
            raise PipelineError(str(error)) from None
        pipeline_cr, version_cr = yaml.safe_load_all(compile_path.read_text(encoding="utf-8"))
        return pipeline_cr, version_cr


def compile_for_up(
    values: dict,
    path: Path,
    *,
    release: str,
    namespace: str = "",
    require_promotion: bool = True,
    leg: str = "",
) -> CompiledPipeline:
    """Compile from resolved, secret-free values into a staged Helm chart."""
    pipeline_cr, version_cr = (
        _compile_documents(values, leg=leg) if leg else _compile_documents(values)
    )
    pipeline_name = pipeline_cr["metadata"]["name"]
    version_spec = version_cr["spec"]
    supports_promotion = _supports_promotion(version_spec["pipelineSpec"])
    if require_promotion and not supports_promotion:
        raise PipelineError("Fine-tuning requires the W-03 gate and promotion artifact contract.")
    if require_promotion and not leg and not _has_receipt_publishers(version_spec["pipelineSpec"]):
        raise PipelineError(
            "Fine-tuning requires the W-03 run-keyed S4 promotion receipt publisher."
        )
    if (leg == "train" or require_promotion and not leg) and values["sdg"]["teacher"]["enabled"]:
        root_parameters = version_spec["pipelineSpec"]["root"]["inputDefinitions"]["parameters"]
        if root_parameters.get("wait_for_teacher_release", {}).get("parameterType") != "BOOLEAN":
            raise PipelineError("An in-cluster teacher requires the W-03 GPU-release barrier.")
    digest = _version_digest(version_spec, values, release, namespace)
    prefix_length = MAX_RESOURCE_NAME_LENGTH - VERSION_DIGEST_LENGTH - 1
    version_name = f"{pipeline_name[:prefix_length].rstrip('-.')}-{digest[:VERSION_DIGEST_LENGTH]}"
    version_cr["metadata"]["name"] = version_spec["displayName"] = version_name
    version_cr["metadata"].setdefault("annotations", {})[COMPILED_DIGEST_ANNOTATION] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump_all([pipeline_cr, version_cr], sort_keys=False), encoding="utf-8"
    )
    return CompiledPipeline(pipeline_name, version_name, digest, supports_promotion)


def _request(operation, **kwargs):
    try:
        return operation(_request_timeout=REQUEST_TIMEOUT_SECONDS, **kwargs)
    except ApiException as error:
        status = error.status
        failure = PipelineError(
            f"DSPA {operation.__name__} failed (HTTP {status})",
            retryable=status in {0, 408, 429, 500, 502, 503, 504},
        )
        failure.status = status
        raise failure from None
    except HTTPError:
        raise PipelineError(
            f"DSPA {operation.__name__} could not connect", retryable=True
        ) from None


def _display_name_filter(name: str) -> str:
    return json.dumps(
        {"predicates": [{"key": "display_name", "operation": "EQUALS", "stringValue": name}]}
    )


def _one_record(records, description: str):
    matches = list(records)
    if len(matches) > 1:
        raise PipelineError(f"DSPA returned multiple matches for {description}")
    return matches[0] if matches else None


class Pipeline:
    """DSPA access scoped to one namespace. Submit exactly once per caller intent."""

    def __init__(
        self,
        host: str,
        token: str,
        namespace: str,
        *,
        ca_file: str | Path | None = None,
        read_object: Callable[[str], bytes | None] | None = None,
        token_provider: Callable[[], str] | None = None,
    ):
        url = urlsplit(host)
        if url.scheme != "https" or not url.hostname or url.username or url.query or url.fragment:
            raise PipelineError("the DSPA endpoint must be an HTTPS URL without credentials")
        if not token:
            raise PipelineError("an OpenShift access token is required for DSPA")
        self._host = host
        self._ca_file = ca_file
        self._token_provider = token_provider
        self._build_client(token)
        self._namespace = namespace
        self._read_object = read_object

    def _build_client(self, token: str) -> None:
        config = Configuration(host=self._host.rstrip("/"), api_key={"authorization": token})
        config.api_key_prefix["authorization"] = "Bearer"
        config.verify_ssl = True
        config.ssl_ca_cert = str(self._ca_file) if self._ca_file else None
        config.retries = False
        api = ApiClient(config)
        self._pipelines = PipelineServiceApi(api)
        self._runs = RunServiceApi(api)

    def _call(self, operation_getter, **kwargs):
        """Run one DSPA call, rebuilding the client once if the token expired.

        ``oc`` sessions expire mid-run on long waits; without a refresh the
        orchestrator would die at ``Waiting for KFP run``. The operation is
        passed as a getter because the retry must rebind to the fresh client.
        """
        try:
            return _request(operation_getter(), **kwargs)
        except PipelineError as error:
            if getattr(error, "status", None) != 401 or self._token_provider is None:
                raise
            self._build_client(self._token_provider())
            return _request(operation_getter(), **kwargs)

    def _matching_records(self, operation_getter, field: str, display_name: str, **kwargs):
        page_token = ""
        seen_tokens = set()
        while True:
            page = self._call(
                operation_getter,
                filter=_display_name_filter(display_name),
                page_size=PAGE_SIZE,
                page_token=page_token,
                **kwargs,
            )
            yield from (
                record
                for record in getattr(page, field) or ()
                if record.display_name == display_name
            )
            page_token = page.next_page_token
            if not page_token:
                return
            if page_token in seen_tokens:
                raise PipelineError(f"DSPA returned a repeated page while listing {field}")
            seen_tokens.add(page_token)

    def find_version(self, compiled: CompiledPipeline) -> PipelineVersion | None:
        pipelines = self._matching_records(
            lambda: self._pipelines.pipeline_service_list_pipelines,
            "pipelines",
            GATE_DISPLAY_NAME if compiled.pipeline_name == GATE_NAME else PIPELINE_DISPLAY_NAME,
            namespace=self._namespace,
        )
        pipeline = _one_record(
            (
                entry
                for entry in pipelines
                if not entry.name or entry.name == compiled.pipeline_name
            ),
            f"pipeline {compiled.pipeline_name}",
        )
        if pipeline is None:
            return None
        if pipeline.error or not pipeline.pipeline_id:
            raise PipelineError(f"DSPA has no usable ID for pipeline {compiled.pipeline_name}")
        versions = self._matching_records(
            lambda: self._pipelines.pipeline_service_list_pipeline_versions,
            "pipeline_versions",
            compiled.version_name,
            pipeline_id=pipeline.pipeline_id,
        )
        version = _one_record(versions, f"pipeline version {compiled.version_name}")
        if version is None:
            return None
        if version.error or not version.pipeline_version_id:
            raise PipelineError(f"DSPA has no usable ID for version {compiled.version_name}")
        return PipelineVersion(pipeline.pipeline_id, version.pipeline_version_id)

    def find_attempt(self, name: str, version: PipelineVersion) -> str | None:
        """Look up an exact attempt. An empty list cannot prove a POST failed."""
        attempts = self._matching_records(
            lambda: self._runs.run_service_list_runs,
            "runs",
            name,
            namespace=self._namespace,
        )
        attempt = _one_record(attempts, f"run attempt {name}")
        if attempt is None:
            return None
        reference = attempt.pipeline_version_reference
        if not reference or (reference.pipeline_id, reference.pipeline_version_id) != (
            version.pipeline_id,
            version.version_id,
        ):
            raise PipelineError(f"DSPA attempt {name} references a different pipeline version")
        if not attempt.run_id:
            raise PipelineError(f"DSPA did not return a run ID for attempt {name}")
        return attempt.run_id

    def submit(
        self,
        name: str,
        version: PipelineVersion,
        params: dict,
        *,
        disable_native_mlflow: bool = False,
    ) -> str:
        """Submit a pipeline run with TLS and no implicit HTTP retries."""
        # Gate containers log scores through their own service-CA-backed MLflow client.
        plugin_options = {"plugins_input": {"mlflow": {"disabled": True}}}
        run = V2beta1Run(
            display_name=name,
            pipeline_version_reference=V2beta1PipelineVersionReference(
                pipeline_id=version.pipeline_id,
                pipeline_version_id=version.version_id,
            ),
            runtime_config=V2beta1RuntimeConfig(parameters=params),
            **(plugin_options if disable_native_mlflow else {}),
        )
        submitted = self._call(lambda: self._runs.run_service_create_run, run=run)
        if not submitted.run_id:
            raise PipelineError(f"DSPA did not return a run ID for attempt {name}")
        return submitted.run_id

    def get_run(self, run_id: str) -> RunStatus:
        run = self._call(lambda: self._runs.run_service_get_run, run_id=run_id)
        if run.run_id != run_id:
            raise PipelineError("DSPA returned a different run")
        details = run.run_details.task_details if run.run_details else None
        tasks = tuple(
            RunTask(task.display_name or "", (task.state or "").lower()) for task in details or ()
        )
        return RunStatus((run.state or "").lower(), tasks, run)

    def read_record_bytes(self, run_id: str, filename: str) -> bytes | None:
        """Read the run-keyed copy of a W-03 KFP record from S4."""
        if filename not in RECEIPT_NAMES:
            raise PipelineError("unknown pipeline receipt filename")
        try:
            canonical_id = str(UUID(run_id))
        except ValueError:
            raise PipelineError("invalid DSPA run ID for receipt lookup") from None
        if self._read_object is None:
            raise PipelineError("no S4 receipt reader configured for DSPA records")
        return self._read_object(f"{RUN_RECEIPT_PREFIX}/{canonical_id}/{filename}")

    def read_record(self, run_id: str, filename: str) -> dict | None:
        """Load a versioned record and reject cross-run records."""
        payload = self.read_record_bytes(run_id, filename)
        return parse_record(run_id, payload) if payload is not None else None


def parse_record(run_id: str, payload: bytes) -> dict:
    try:
        receipt = json.loads(payload)
    except (UnicodeDecodeError, ValueError):
        raise PipelineError("pipeline receipt is not valid JSON") from None
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("schema_version")) is not int
        or receipt["schema_version"] != 1
        or receipt.get("run_id") != run_id
    ):
        raise PipelineError("pipeline receipt has an unsupported schema or a different run ID")
    return receipt
