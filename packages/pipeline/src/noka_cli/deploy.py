"""Reconcile infrastructure, a promotion attempt, and verified chat serving."""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from botocore.exceptions import BotoCoreError, ClientError
from common.checkpoint_manifest import SHA256_PATTERN
from common.evaluation_policy import RUBRICS, STRICT_RUBRIC
from common.k8s import evaluation_predictor_name
from common.telecom_gate import (
    DEFAULT_DEMO_MIN_CORRECT,
    SAMPLE_COUNT,
    gate_status,
    validate_admission,
)
from common.telecom_gate import POLICY as TELECOM_POLICY
from noka_pipeline.compile import GATE_MANIFEST, TRAIN_MANIFEST
from noka_pipeline.up_pipeline import (
    CompiledPipeline,
    Pipeline,
    PipelineError,
    PipelineVersion,
    compile_for_up,
    parse_record,
)

from .checks import (
    INFRA_TIMEOUT,
    KSERVE_LABEL,
    capacity_with_serving,
    predictor_name,
    preflight,
    ready_condition,
    verify_chat,
    wait_moderation,
    wait_predictor,
)
from .cluster import Cluster, UpError, healthy, request, wait_for
from .config import PGVECTOR_SECRET, Config, new_secret, raw_checkpoint_prefix
from .release import Release, digest, job_name
from .state import ReleaseState, release_lock
from .storage import SEED_DATASET_KEY, Storage, corpus_digest, open_storage, secret_value

RUN_TERMINAL = {"succeeded", "failed", "canceled", "cancelled", "skipped"}
# KFP's Kubernetes pipeline store matches a PipelineVersion CR to its
# pipeline by this label (value: the Pipeline CR UID) and, on the
# by-name paths, by owner reference; its admission webhook normally
# stamps both on create.
PIPELINE_ID_LABEL = "pipelines.kubeflow.org/pipeline-id"
PIPELINE_NAME_LABEL = "pipelines.kubeflow.org/pipeline"
PIPELINE_API_VERSION = "pipelines.kubeflow.org/v2beta1"
GPU_RELEASE_TIMEOUT = 10 * 60
JOBSET_LABEL = "jobset.sigs.k8s.io/jobset-name"
RUN_LABEL = "noka-pipeline-run"
EVAL_PREDICTOR_ROLES = ("base", "osft")
OGX_PORT = 8321
BACKING_SECRETS = {
    "pgvector": ("user", "password", "host", "port", "dbname"),
    "s4-credentials": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
}
# The pgvector StatefulSet's claim (subchart fullname "pgvector" +
# volumeClaimTemplate "pg-data"): a surviving claim means the database
# was initialized with credentials a fresh Secret would not match.
PGVECTOR_DATA_CLAIM = "pg-data-pgvector-0"
STAGED_MANIFEST = "_manifest.json"
RECEIPT_POLICY = "noka-three-way-v1"


class RunFailed(UpError):
    """KFP reported a terminal run that cannot be activated."""


def _verified_manifest(state: ReleaseState, checkpoint: str) -> str:
    if checkpoint and checkpoint == state.values.get("verified_checkpoint"):
        return state.values.get("verified_manifest_sha256", "")
    return ""


def phase_values(
    values: dict, checkpoint: str, *, hold: bool, teacher: bool = False, manifest_sha256: str = ""
) -> dict:
    phase = deepcopy(values)
    serving = phase["serving"]
    serving["promotedManifestSha256"] = manifest_sha256 if checkpoint else ""
    serving["holdChatbot"] = hold
    serving["rawCheckpoint"] = bool(checkpoint and _is_raw_checkpoint(values, checkpoint))
    serving["promotedCheckpointUri"] = checkpoint
    phase["sdg"]["teacher"]["enabled"] = teacher
    if serving["device"] == "gpu" and checkpoint:
        model = predictor_name(phase)
        phase["ogx-ai"]["models"]["noka-llm"]["url"] = f"http://{model}-vllm:80/v1"
    return phase


def compile_deployment(
    config: Config, output: Path, *, require_promotion: bool, leg: str = ""
) -> CompiledPipeline:
    return compile_for_up(
        config.values,
        output,
        namespace=config.namespace,
        release=config.release,
        require_promotion=require_promotion,
        **({"leg": leg} if leg else {}),
    )


def _secret_copy(secret: dict, namespace: str) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": secret["metadata"]["name"], "namespace": namespace},
        "type": secret.get("type", "Opaque"),
        "data": secret["data"],
    }


def _backup_name(release: str, name: str) -> str:
    return f"{release}-up-migration-{name}"


def prepare_secrets(cluster: Cluster, config: Config, installed: bool) -> dict[str, dict]:
    entered = {secret["metadata"]["name"]: secret for secret in config.secrets}
    names = set(config.required_secrets) | set(entered) | {"hf-token", "eval-judge-key"}
    return {
        name: saved
        for name in sorted(names)
        if (saved := _prepare_secret(cluster, config, name, entered.get(name), installed))
    }


def _prepare_secret(
    cluster: Cluster, config: Config, name: str, desired: dict | None, installed: bool
) -> dict | None:
    existing = cluster.get("secret", name)
    backup_name = _backup_name(config.release, name)
    backup = cluster.get("secret", backup_name)
    if not existing and backup:
        restored = _secret_copy(backup, cluster.namespace)
        restored["metadata"]["name"] = name
        cluster.apply(restored)
        existing = restored
    if not (desired or existing) and name in config.required_secrets:
        if name == PGVECTOR_SECRET and cluster.get("pvc", PGVECTOR_DATA_CLAIM):
            raise UpError(
                f"Secret {name} is gone but database claim {PGVECTOR_DATA_CLAIM} "
                "survived: a fresh random password would be rejected by the "
                f"existing database. Delete claim {PGVECTOR_DATA_CLAIM} for a "
                "fresh database, or set PGVECTOR_PASSWORD to the original "
                "credential."
            )
        desired = None if installed else new_secret(config, name)
        if not desired:
            raise UpError(f"Provision the required Secret {name} before deploying.")
    if desired:
        _sync_secret(cluster, name, existing, desired)
        existing = cluster.get("secret", name)
    _check_secret(name, existing)
    if name in BACKING_SECRETS:
        # Backing-service credentials outlive the release: refresh the
        # migration copy every run so a deleted primary (an uninstall of a
        # release that owned it) restores instead of regenerating random
        # credentials the surviving database would reject.
        saved = _secret_copy(existing, cluster.namespace)
        saved["metadata"]["name"] = backup_name
        cluster.apply(saved)
        return _secret_copy(existing, cluster.namespace)
    annotations = existing.get("metadata", {}).get("annotations", {})
    if annotations.get("meta.helm.sh/release-name") == config.release:
        saved = _secret_copy(existing, cluster.namespace)
        saved["metadata"]["name"] = backup_name
        cluster.apply(saved)
        return _secret_copy(existing, cluster.namespace)
    return _secret_copy(existing, cluster.namespace) if backup else None


def _check_secret(name: str, secret: dict) -> None:
    fields = secret.get("data", {})
    missing = [key for key in BACKING_SECRETS.get(name, ()) if not secret_value(fields, key)]
    if missing:
        raise UpError(f"Secret {name} is missing required keys: {', '.join(missing)}.")


def _sync_secret(cluster: Cluster, name: str, existing: dict, desired: dict) -> None:
    if not existing:
        cluster.apply(desired)
        return
    fields = existing.get("data", {})
    changes = {
        key: value
        for key, value in desired["stringData"].items()
        if secret_value(fields, key) != value
    }
    if not changes:
        return
    if name in BACKING_SECRETS:
        raise UpError(
            f"Configured credentials differ from the active {name} Secret. Rotate the backing service first."
        )
    cluster.apply(desired)


@dataclass(frozen=True)
class Activation:
    checkpoint: str
    training_digest: str = ""
    manifest_sha256: str = ""
    report_score: float | None = None


class Orchestrator:
    def __init__(self, config: Config, cluster: Cluster, release: Release, *, retry_failed: bool):
        self.config = config
        self.cluster = cluster
        self.release = release
        self.retry_failed = retry_failed
        self.compiled: CompiledPipeline | None = None
        self.compiled_gate: CompiledPipeline | None = None
        self.legacy_secrets: dict[str, dict] = {}
        self.chart_digest = ""

    def prepare(self) -> None:
        preflight(self.cluster, self.config)
        if self.config.run_finetune:
            self._compile_pipelines()
        self.chart_digest = digest(
            {
                path.relative_to(self.release.chart).as_posix(): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in self.release.chart.rglob("*")
                if path.is_file()
            }
        )
        checkpoint = self.config.checkpoint_uri
        if checkpoint and _is_raw_checkpoint(self.config.values, checkpoint):
            checkpoint = ""
        self.release.render(phase_values(self.config.values, checkpoint, hold=True))

    def _compile_pipelines(self) -> None:
        files = self.release.chart / "files"
        gate = self.config.values["pipelines"].get("gate") or {}
        if gate.get("url"):
            self.compiled = compile_deployment(
                self.config, files / TRAIN_MANIFEST, require_promotion=False, leg="train"
            )
            self.compiled_gate = compile_deployment(
                self.config,
                files / GATE_MANIFEST,
                require_promotion=gate["mode"] == "enforce",
                leg="gate",
            )
            self.config.values["orchestration"]["gateDigest"] = self.compiled_gate.digest
        else:
            self.compiled = compile_deployment(
                self.config, files / "pipeline-manifest.yaml", require_promotion=True
            )
        self.config.values["orchestration"]["pipelineDigest"] = self.compiled.digest

    def check(self) -> None:
        self.prepare()
        state = ReleaseState(self.cluster, self.config.release)
        if (
            self.config.mode == "gpu"
            and self.config.values["serving"]["requirePromotedCheckpoint"]
            and not (
                self.compiled
                or self.config.checkpoint_uri
                or state.values.get("verified_checkpoint")
            )
        ):
            raise UpError("GPU chat needs PROMOTED_CHECKPOINT_URI or RUN_FINETUNE_PIPELINE=true.")

    def run(self) -> str:
        self.check()
        if not self.cluster.get("namespace", self.config.namespace):
            self.cluster.oc("create", "namespace", self.config.namespace)
        with release_lock(self.cluster, self.config.release):
            return self.reconcile(ReleaseState(self.cluster, self.config.release))

    def reconcile(self, state: ReleaseState) -> str:
        status = self.release.status()
        previous = _verified_revision(status, state)
        self._recover_helm(status, previous, state)
        chosen = ""
        if self.config.mode == "gpu":
            chosen = self.config.checkpoint_uri or self._recorded_checkpoint(state)
        if (
            not chosen
            and self.config.mode == "gpu"
            and self.config.values["serving"]["requirePromotedCheckpoint"]
            and not self.compiled
        ):
            raise UpError("GPU chat needs PROMOTED_CHECKPOINT_URI or RUN_FINETUNE_PIPELINE=true.")
        active_attempt = attempt_in_progress(state)
        if active_attempt and not self.compiled:
            raise UpError(
                "A fine-tuning attempt is in progress. Restore its original configuration to resume it."
            )
        identity = self._seed_identity()
        training_config = self._training_identity(identity)
        if active_attempt:
            expected_config = state.values.get("training_config_digest") or state.values.get(
                "training_digest"
            )
            actual_config = training_config
            if "training_config_digest" not in state.values:
                actual_config = self._training_identity(identity, legacy=True)
            if expected_config != actual_config:
                raise UpError(
                    "The in-flight run uses different inputs. Resume it with its original configuration."
                )
        self.legacy_secrets = prepare_secrets(self.cluster, self.config, installed=bool(status))
        selected = self._reconcile_training(state, chosen, identity, training_config)
        # Report mode scores the candidate and serves it regardless; only a
        # failed run keeps the previous serving.
        url = self._activate(state, selected, previous)
        # Printed only once activation held, so stdout never claims a
        # serving checkpoint that a rollback has already displaced.
        if selected.report_score is not None:
            gate = self.config.values["pipelines"]["gate"]
            print(
                report_message(
                    selected.checkpoint,
                    selected.report_score,
                    gate.get("demoMinCorrect", DEFAULT_DEMO_MIN_CORRECT),
                ),
                flush=True,
            )
        return url

    def _reconcile_training(
        self, state: ReleaseState, chosen: str, identity: str, training_config: str
    ) -> Activation:
        if attempt_in_progress(state):
            return self._train(state, chosen, identity, training_config)
        training = ""
        if self.compiled:
            if state.values.get("training_config_digest") != training_config:
                return self._train(state, chosen, identity, training_config)
            self.cluster.check_write()
            with self._storage() as storage:
                if self.config.corpus_custom_dir and not self.config.corpus_manifest_uri:
                    storage.upload_corpus(self.config.corpus_custom_dir)
                if self.compiled_gate:
                    _, _, _, training = self._split_inputs(storage, training_config)
                else:
                    training = digest([training_config, _run_params(self.config, storage)])
            if state.values.get("verified_training_digest") != training:
                pending = self._pending_activation(state, training)
                return pending or self._train(state, chosen, identity, training_config)
            if self.compiled_gate and self.config.values["pipelines"]["gate"]["mode"] == "report":
                return Activation(
                    state.values["report_checkpoint"],
                    training,
                    report_score=state.values["report_accuracy"],
                )
        previous = state.values.get("verified_checkpoint", "") if self.config.mode == "gpu" else ""
        baseline = phase_values(
            self.config.values,
            previous,
            hold=not state.values.get("verified_revision"),
            manifest_sha256=_verified_manifest(state, previous),
        )
        self._apply_phase(baseline)
        self._seed(baseline, identity)
        return Activation(chosen, training)

    def _pending_activation(self, state: ReleaseState, training: str) -> Activation | None:
        if state.values.get("training_digest") != training:
            return None
        if state.values.get("pending_checkpoint"):
            return Activation(
                state.values["pending_checkpoint"],
                training,
                state.values["pending_manifest_sha256"],
            )
        if state.values.get("failure") and not self.retry_failed:
            raise UpError(f"{state.values['failure']} Use make up RETRY_FAILED=1 after cleanup.")
        return None

    def _recover_helm(self, status: dict, previous: int, state: ReleaseState) -> None:
        condition = status.get("info", {}).get("status", "")
        if not condition.startswith("pending-"):
            return
        if not previous:
            raise UpError(
                "Helm is pending with no verified revision. Resolve the pending Helm operation and rerun make up."
            )
        if self.config.mode == "gpu" and attempt_in_progress(state):
            self._check_recovery_run(state)
        self._rollback_and_verify(previous, state.values.get("verified_checkpoint", ""))

    def _check_recovery_run(self, state: ReleaseState) -> None:
        run_id = state.values.get("run_id")
        if not run_id:
            raise UpError(
                "Helm recovery is blocked until the pending pipeline submission is resolved."
            )
        with self._storage() as storage:
            status = self._pipeline(storage).get_run(run_id)
        reference = status.raw.pipeline_version_reference
        if (
            not reference
            or reference.pipeline_version_id != state.values.get("version_id")
            or status.state not in RUN_TERMINAL
        ):
            raise UpError(f"Helm recovery requires matching terminal status for KFP run {run_id}.")
        _wait_for_run_release(self.cluster, run_id)
        if self.config.values["sdg"]["teacher"]["enabled"]:
            _wait_for_pods(self.cluster, "app=sdg-teacher", "teacher GPUs")

    def _seed_identity(self) -> str:
        values = self.config.values
        return digest(
            [
                values["bootstrap"],
                values["global"]["imageRegistry"],
                values["global"]["imageTag"],
                values["corpus"],
                values["embedding"],
                values["bff"]["ogxVectorStoreName"],
                corpus_digest(self.config.corpus_custom_dir),
            ]
        )

    def _training_identity(self, seed: str, *, legacy: bool = False) -> str:
        if self.compiled is None:
            return ""
        if self.compiled_gate:
            return digest([self.compiled.digest, self.config.dataset_s3_key])
        inputs = [
            self.compiled.digest,
            seed,
            self.config.dataset_s3_key,
            self.config.corpus_manifest_sha256,
            self.config.judge_revision,
        ]
        if not legacy:
            inputs.append(self.config.corpus_manifest_uri)
        return digest(inputs)

    def _phase_digest(self, values: dict) -> str:
        phase_input: list[object] = [self.chart_digest, values]
        if self.config.helm_extra_args:
            phase_input.append(list(self.config.helm_extra_args))
        return digest(phase_input)

    def _apply_phase(self, values: dict) -> int:
        desired = deepcopy(values)
        phase = self._phase_digest(desired)
        desired["orchestration"]["phaseDigest"] = phase
        status = self.release.status()
        if status.get("info", {}).get("status") == "deployed":
            if self.release.values().get("orchestration", {}).get("phaseDigest") == phase:
                return int(status["version"])
        try:
            return self.release.apply(desired)
        finally:
            for name, secret in self.legacy_secrets.items():
                if not self.cluster.get("secret", name):
                    self.cluster.apply(secret)

    def _seed(self, values: dict, identity: str) -> None:
        self._job(values, identity, "bootstrap")
        if self.config.mode == "cpu-dev" and values["mlflow"]["enabled"]:
            cpu = values["serving"]["cpu"]
            if cpu["modelRegistry"]["enabled"] and cpu["modelUrl"]:
                self._job(values, digest([identity, cpu]), "modelSync")
        if self.config.corpus_custom_dir:
            self.cluster.check_write()
            with self._storage() as storage:
                storage.upload_corpus(self.config.corpus_custom_dir)
        wait_for(
            "OGX data service",
            lambda: healthy(self.cluster, "ogx-ai", OGX_PORT, "/v1/health"),
            INFRA_TIMEOUT,
        )
        self._job(values, identity, "seed")
        with self._storage() as storage:
            if not storage.has(SEED_DATASET_KEY):
                raise UpError(
                    "Seed Job is complete but its S4 output is missing. Reconcile the seed Job and retry."
                )
        _verify_vector_store(self.cluster, values["bff"]["ogxVectorStoreName"])

    def _storage(self):
        return open_storage(self.cluster, self.config.values["bootstrap"]["bucket"])

    def _job(self, values: dict, identity: str, job: str) -> None:
        job_identity = (
            digest([identity, list(self.config.helm_extra_args)])
            if self.config.helm_extra_args
            else identity
        )
        self.release.run_job(
            values, job_name(self.config.release, job, job_identity), job, retry=self.retry_failed
        )

    def _train(
        self, state: ReleaseState, chosen: str, identity: str, training_config: str
    ) -> Activation:
        previous = int(state.values.get("verified_revision", 0))
        if not attempt_in_progress(state):
            retry_gate = self.compiled_gate and (
                state.values.get("candidate_training_config") == training_config
            )
            state.save(teacher_released=bool(retry_gate))
        values = self._training_phase(state, chosen)
        try:
            self._seed(values, identity)
            wait_moderation(self.cluster, values, self.config.release)
            with self._storage() as storage:
                activation = self._run_pipeline(state, storage, training_config)
        except RunFailed as error:
            state.save(failure=str(error), pending_checkpoint="")
            retained = state.values.get("training_serving_checkpoint", "")
            self._apply_phase(
                phase_values(
                    self.config.values,
                    retained,
                    manifest_sha256=_verified_manifest(state, retained),
                    hold=not retained,
                )
            )
            if previous and not retained:
                self._restore(previous, chosen or state.values.get("report_checkpoint", ""))
            raise
        if activation.report_score is not None:
            state.save(
                verified_training_digest=activation.training_digest,
                report_checkpoint=activation.checkpoint,
                report_accuracy=activation.report_score,
                report_manifest_sha256=activation.manifest_sha256,
                attempt="",
                run_id="",
                version_id="",
                failure="",
            )
            return activation
        state.save(
            training_digest=activation.training_digest,
            pending_checkpoint=activation.checkpoint,
            pending_manifest_sha256=activation.manifest_sha256,
            failure="",
        )
        return activation

    def _training_phase(self, state: ReleaseState, chosen: str) -> dict:
        teacher = self.config.values["sdg"]["teacher"]["enabled"] and not state.values.get(
            "teacher_released"
        )
        if teacher and attempt_in_progress(state) and (run_id := state.values.get("run_id")):
            teacher = not self.cluster.get("configmap", _teacher_ack_name(run_id))
        if attempt_in_progress(state):
            retained = state.values.get("training_serving_checkpoint", "")
            if retained and not self._checkpoint_exists(retained):
                retained = ""
                state.save(training_serving_checkpoint="")
        else:
            retained = self._retain_serving(chosen, training=True, teacher=teacher)
            state.save(training_serving_checkpoint=retained)
        if not retained:
            print("Chatbot waiting for a promoted checkpoint.", flush=True)
        values = phase_values(
            self.config.values,
            retained,
            manifest_sha256=_verified_manifest(state, retained),
            hold=not retained,
            teacher=teacher,
        )
        self._apply_phase(values)
        if chosen and not retained:
            _wait_for_predictor_release(self.cluster, self.config.values)
        return values

    def _retain_serving(self, checkpoint: str, *, training: bool, teacher: bool = False) -> str:
        if not checkpoint:
            return ""
        if capacity_with_serving(
            self.cluster, self.config.values, training=training, teacher=teacher
        ):
            return checkpoint
        if self.config.allow_serving_downtime:
            return ""
        raise UpError(
            "Serving shares the required GPU capacity. Set ALLOW_SERVING_DOWNTIME=true to drain chat."
        )

    def _checkpoint_exists(self, checkpoint: str) -> bool:
        """Whether the checkpoint still has its S4 completion marker.

        The S4 bucket can be wiped independently of the release state (a
        reinstall without the PVC keep policy did exactly that), so a
        recorded checkpoint must be existence-checked before serving
        retains it; retaining a missing checkpoint crash-loops the held
        predictor on fetch.
        """
        if not checkpoint:
            return False
        with self._storage() as storage:
            try:
                storage.check_checkpoint(checkpoint, self.config.values["serving"]["modelId"])
            except UpError:
                return False
        return True

    def _recorded_checkpoint(self, state: ReleaseState) -> str:
        """The state's verified checkpoint, dropped when its data is gone."""
        checkpoint = state.values.get("verified_checkpoint", "")
        if not checkpoint or self._checkpoint_exists(checkpoint):
            return checkpoint
        print(
            f"Recorded checkpoint {checkpoint} no longer exists in S4; dropping it.",
            flush=True,
        )
        state.save(
            verified_checkpoint="",
            verified_manifest_sha256="",
            # The training digest must go with it: a surviving digest makes
            # _reconcile_training treat the training as still verified and
            # hand an empty checkpoint to activation.
            verified_training_digest="",
            training_serving_checkpoint="",
            pending_checkpoint="",
            pending_manifest_sha256="",
        )
        return ""

    def _run_pipeline(
        self, state: ReleaseState, storage: Storage, training_config: str
    ) -> Activation:
        pipeline = self._pipeline(storage)
        _link_version_crs(self.cluster, (self.compiled, self.compiled_gate))
        if self.compiled_gate:
            return self._run_split_pipeline(pipeline, state, storage, training_config)
        version = wait_for(
            "exact registered pipeline version",
            lambda: _find_version(pipeline, self.compiled),
            INFRA_TIMEOUT,
        )
        run_id = self._get_or_submit(pipeline, version, state, storage, training_config)
        stop = self._observe_run(pipeline, storage, state, run_id, version)
        _wait_for_run_release(self.cluster, run_id)
        if stop != "succeeded":
            raise RunFailed(_failure_message(pipeline, run_id, stop))
        try:
            osft_values = self.config.values.get("osft") or {}
            checkpoint_run_id = (
                osft_values.get("reuseCheckpointRunId")
                if osft_values.get("reuseCheckpointInPlace")
                else None
            )
            uri, sha = _promotion(
                pipeline,
                storage,
                run_id,
                self.config.values["serving"]["modelId"],
                rubric=RUBRICS[self.config.values["pipelines"].get("evalQualityProfile", "strict")],
                checkpoint_run_id=checkpoint_run_id,
            )
        except (UpError, PipelineError, BotoCoreError, ClientError) as error:
            raise RunFailed(
                f"KFP run {run_id} completed without usable promotion evidence."
            ) from error
        return Activation(uri, state.values["training_digest"], sha)

    def _split_inputs(self, storage: Storage, training_config: str) -> tuple:
        dataset = (
            storage.freeze_dataset(self.config.dataset_s3_key) if self.config.dataset_s3_key else ""
        )
        train_params = {"dataset_s3_key": dataset}
        if self.config.values["sdg"]["teacher"]["enabled"]:
            train_params["wait_for_teacher_release"] = True
        gate_params = {}
        if self.config.values["pipelines"]["gate"]["mode"] == "enforce":
            uri = self.config.corpus_manifest_uri
            sha = self.config.corpus_manifest_sha256
            if not uri:
                uri, sha = storage.corpus_manifest()
            gate_params.update(corpus_manifest_uri=uri, corpus_manifest_sha256=sha)
        train_digest = digest([training_config, train_params])
        activation_digest = digest([train_digest, self.compiled_gate.digest, gate_params])
        return train_params, gate_params, train_digest, activation_digest

    def _run_split_pipeline(self, pipeline, state, storage, training_config) -> Activation:
        train, gate, train_digest, activation_digest = self._split_inputs(storage, training_config)
        if attempt_in_progress(state) and state.values.get("training_digest") != activation_digest:
            raise UpError("The active split pipeline uses different inputs.")
        candidate_run = state.values.get("candidate_run")
        if not candidate_run or state.values.get("candidate_train_digest") != train_digest:
            candidate_run = self._run_leg(
                pipeline,
                state,
                storage,
                training_config,
                self.compiled,
                train,
                activation_digest,
            )
            candidate = self._read_candidate(pipeline, storage, candidate_run)
            state.save(
                candidate_run=candidate_run,
                candidate_train_digest=train_digest,
                candidate_training_config=training_config,
                run_id="",
                attempt="",
                version_id="",
                teacher_released=True,
            )
        else:
            candidate = self._read_candidate(pipeline, storage, candidate_run)
        gate["checkpoint_uri"] = candidate["raw_uri"]
        gate_run = self._run_leg(
            pipeline,
            state,
            storage,
            training_config,
            self.compiled_gate,
            gate,
            activation_digest,
        )
        return self._gate_activation(pipeline, storage, candidate, gate_run, activation_digest)

    def _run_leg(self, pipeline, state, storage, training_config, compiled, params, activation_id):
        version = wait_for(
            f"registered {compiled.pipeline_name} version",
            lambda: _find_version(pipeline, compiled),
            INFRA_TIMEOUT,
        )
        run_id = self._get_or_submit(
            pipeline,
            version,
            state,
            storage,
            training_config,
            params=params,
            activation_digest=activation_id,
            disable_native_mlflow=compiled is self.compiled_gate,
        )
        stop = self._observe_run(pipeline, storage, state, run_id, version)
        _wait_for_run_release(self.cluster, run_id)
        if stop != "succeeded":
            raise RunFailed(_failure_message(pipeline, run_id, stop))
        return run_id

    def _read_candidate(self, pipeline, storage, run_id) -> dict:
        receipt = pipeline.read_record(run_id, "candidate.json") or {}
        sha = receipt.get("manifest_sha256", "")
        model = self.config.values["serving"]["modelId"]
        uri = receipt.get("raw_uri")
        if (
            receipt.get("base_model") != model
            or not isinstance(sha, str)
            or not SHA256_PATTERN.fullmatch(sha)
            or not isinstance(uri, str)
            or not uri.startswith("s3://")
        ):
            raise RunFailed(f"KFP run {run_id} did not publish a usable candidate.")
        _check_staged_manifest(storage, uri, sha)
        return receipt

    def _gate_activation(self, pipeline, storage, candidate, gate_run, activation_id) -> Activation:
        gate_payload = pipeline.read_record_bytes(gate_run, "gate.json")
        if not gate_payload:
            raise RunFailed(f"KFP run {gate_run} did not publish an evaluation receipt.")
        gate = parse_record(gate_run, gate_payload)
        candidate = {**candidate, "run_id": gate_run}
        mode = self.config.values["pipelines"]["gate"]["mode"]
        if mode == "report":
            if (
                gate["policy"] != TELECOM_POLICY
                or gate["mode"] != mode
                or gate["status"] != mode
                or gate_status(gate["scores"], mode) != mode
                or any(gate[name] != candidate[name] for name in ("raw_uri", "manifest_sha256"))
            ):
                raise RunFailed(f"KFP run {gate_run} published an inconsistent report.")
            return Activation(
                candidate["raw_uri"],
                activation_id,
                candidate["manifest_sha256"],
                gate["scores"]["candidate"]["accuracy"],
            )
        try:
            model = self.config.values["serving"]["modelId"]
            validate_admission(gate, candidate, gate_run, candidate["raw_uri"], model)
            receipt = pipeline.read_record(gate_run, "promotion.json") or {}
            uri, sha = _validate_telecom_promotion(
                storage, gate_run, model, receipt, gate, gate_payload
            )
        except (ValueError, KeyError, UpError, PipelineError, BotoCoreError, ClientError) as error:
            raise RunFailed(
                f"KFP run {gate_run} completed without usable promotion evidence."
            ) from error
        return Activation(uri, activation_id, sha)

    def _pipeline(self, storage: Storage) -> Pipeline:
        dspa = self.config.values["pipelines"]["name"]
        route_name = f"ds-pipeline-{dspa}"

        def ready_route():
            application = self.cluster.get("datasciencepipelinesapplication", dspa)
            route = self.cluster.get("route", route_name)
            return route.get("spec", {}).get("host") if ready_condition(application) else None

        host = wait_for("DSPA Ready and its API route", ready_route, INFRA_TIMEOUT)
        token = self.cluster.oc("whoami", "-t").strip()
        return Pipeline(
            f"https://{host}",
            token,
            self.config.namespace,
            ca_file=self.config.kfp_ca_file,
            read_object=storage.read,
            # An oc session can expire while a run is observed for hours;
            # on HTTP 401 the client re-reads the token from the kubeconfig
            # instead of dying at "Waiting for KFP run".
            token_provider=lambda: self.cluster.oc("whoami", "-t").strip(),
        )

    def _get_or_submit(
        self,
        pipeline: Pipeline,
        version: PipelineVersion,
        state: ReleaseState,
        storage: Storage,
        training_config: str,
        *,
        params: dict | None = None,
        activation_digest: str = "",
        disable_native_mlflow: bool = False,
    ) -> str:
        if attempt_in_progress(state):
            if state.values.get("version_id") != version.version_id:
                raise UpError("The active run references a different pipeline version.")
            run_id = state.values.get("run_id") or pipeline.find_attempt(
                state.values["attempt"], version
            )
            if not run_id:
                raise UpError(
                    "Pipeline submission is unresolved. Verify the attempt in DSPA before creating a new run."
                )
            state.save(run_id=run_id)
            return run_id
        self.cluster.check_write()
        params = _run_params(self.config, storage) if params is None else params
        attempt = f"{self.config.release[:30]}-{uuid4().hex[:20]}"
        state.save(
            attempt=attempt,
            run_id="",
            training_digest=activation_digest or digest([training_config, params]),
            training_config_digest=training_config,
            version_id=version.version_id,
            failure="",
            pending_checkpoint="",
            teacher_released=bool(activation_digest and "checkpoint_uri" in params),
        )
        self.cluster.check_write()
        run_id = pipeline.submit(
            attempt, version, params, disable_native_mlflow=disable_native_mlflow
        )
        state.save(run_id=run_id)
        return run_id

    def _observe_run(
        self,
        pipeline: Pipeline,
        storage: Storage,
        state: ReleaseState,
        run_id: str,
        version: PipelineVersion,
    ) -> str:
        previous = None
        teacher = self.config.values["sdg"]["teacher"]["enabled"] and not state.values.get(
            "teacher_released"
        )
        timeouts = self.config.values["pipelines"]["timeouts"]

        def probe():
            nonlocal previous, teacher
            try:
                status = pipeline.get_run(run_id)
            except PipelineError as error:
                if error.retryable:
                    return None
                raise
            reference = status.raw.pipeline_version_reference
            if not reference or (reference.pipeline_id, reference.pipeline_version_id) != (
                version.pipeline_id,
                version.version_id,
            ):
                raise UpError(
                    "The observed run is bound to a different or unknown pipeline version."
                )
            progress = (status.state, status.tasks)
            if progress != previous:
                print(
                    f"KFP run {run_id}: {status.state} "
                    + ", ".join(f"{task.name}={task.state}" for task in status.tasks),
                    flush=True,
                )
                previous = progress
            if status.state in RUN_TERMINAL:
                return status.state
            if teacher and any(
                task.name == "sdg" and task.state == "succeeded" for task in status.tasks
            ):
                teacher = not self._release_teacher(storage, state, run_id)
            return None

        return str(wait_for(f"KFP run {run_id}", probe, sum(timeouts.values()) + INFRA_TIMEOUT))

    def _release_teacher(self, storage: Storage, state: ReleaseState, run_id: str) -> bool:
        configured_key = self.config.values["osft"]["trainDataS3Key"]
        training_key = f"{configured_key.removesuffix('.jsonl')}-{run_id}.jsonl"
        if not storage.has(training_key):
            raise UpError(f"KFP run {run_id} did not publish its expected SDG output.")
        retained = state.values.get("training_serving_checkpoint", "")
        self._apply_phase(
            phase_values(
                self.config.values,
                retained,
                manifest_sha256=_verified_manifest(state, retained),
                hold=not retained,
            )
        )
        _wait_for_pods(self.cluster, "app=sdg-teacher", "teacher GPUs")
        self.cluster.apply(
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": _teacher_ack_name(run_id), "namespace": self.config.namespace},
                "data": {"run_id": run_id, "training_key": training_key},
            }
        )
        state.save(teacher_released=True)
        return True

    def _activate(self, state: ReleaseState, activation: Activation, previous: int) -> str:
        checkpoint = activation.checkpoint
        manifest_sha256 = activation.manifest_sha256 or _verified_manifest(state, checkpoint)
        if checkpoint:
            with self._storage() as storage:
                model = self.config.values["serving"]["modelId"]
                if _is_raw_checkpoint(self.config.values, checkpoint):
                    if checkpoint == state.values.get("report_checkpoint"):
                        manifest_sha256 = state.values.get("report_manifest_sha256", "")
                    if not manifest_sha256:
                        raise UpError(
                            "A manual candidate activation requires its verified report receipt."
                        )
                    storage.check_checkpoint(
                        checkpoint, model, raw_prefix=raw_checkpoint_prefix(self.config.values)
                    )
                else:
                    storage.check_checkpoint(checkpoint, model)
                if manifest_sha256:
                    _check_staged_manifest(storage, checkpoint, manifest_sha256)
        desired = phase_values(
            self.config.values, checkpoint, hold=False, manifest_sha256=manifest_sha256
        )
        held = phase_values(
            self.config.values, checkpoint, hold=True, manifest_sha256=manifest_sha256
        )
        current = state.values.get("verified_checkpoint")
        replacing = current and current != checkpoint and self.config.mode == "gpu"
        must_drain = (
            replacing
            and self._predictor_needs_replacement(checkpoint)
            and not self._retain_serving(current, training=False)
        )
        try:
            configuration = self._phase_digest(desired)
            if state.values.get("verified_phase") != configuration:
                if must_drain:
                    self._apply_phase(phase_values(self.config.values, "", hold=True))
                    _wait_for_predictor_release(self.cluster, self.config.values)
                self._apply_phase(held)
            wait_predictor(self.cluster, desired, checkpoint, self.config.release)
            wait_moderation(self.cluster, desired, self.config.release)
            revision = self._apply_phase(desired)
            url = verify_chat(self.cluster, desired, self.config.release)
        except (UpError, URLError, TimeoutError, ValueError):
            if previous and self.config.mode == "gpu":
                self._apply_phase(phase_values(self.config.values, "", hold=True))
            else:
                self._apply_phase(held)
            if previous:
                # verified_checkpoint is empty when its S4 copy was dropped,
                # but the rolled-back release still serves that checkpoint:
                # fall back to the report record or wait_predictor probes a
                # base-model ISVC name that never exists and spins to timeout.
                self._restore(
                    previous,
                    state.values.get("verified_checkpoint")
                    or state.values.get("report_checkpoint", ""),
                )
            raise
        state.save(
            verified_checkpoint=checkpoint,
            verified_manifest_sha256=manifest_sha256,
            verified_training_digest=activation.training_digest,
            verified_revision=revision,
            # Ties the revision to this release generation so a helm
            # reinstall (revisions restart at 1) cannot leave _verified_revision
            # trusting a revision the recreated release never had.
            verified_release=self.release.status().get("info", {}).get("first_deployed", ""),
            verified_phase=configuration,
            pending_checkpoint="",
            attempt="",
            run_id="",
            failure="",
            teacher_released=False,
        )
        for name in self.legacy_secrets:
            self.cluster.delete("secret", _backup_name(self.config.release, name))
        return url

    def _predictor_needs_replacement(self, checkpoint: str) -> bool:
        model = predictor_name(self.config.values)
        predictor = self.cluster.get("inferenceservice", f"{model}-tuned")
        if not predictor:
            return False
        init = predictor.get("spec", {}).get("predictor", {}).get("initContainers", ())
        return not any(
            container["name"] == "fetch-checkpoint"
            and (container.get("args") or [""])[0] == checkpoint
            for container in init
        )

    def _restore(self, previous: int, checkpoint: str) -> None:
        if self.config.mode == "gpu":
            _wait_for_predictor_release(self.cluster, self.config.values)
            if self.config.values["sdg"]["teacher"]["enabled"]:
                _wait_for_pods(self.cluster, "app=sdg-teacher", "teacher GPUs")
        self._rollback_and_verify(previous, checkpoint)

    def _rollback_and_verify(self, previous: int, checkpoint: str) -> None:
        self.release.rollback(previous)
        values = self.release.values()
        # The caller's checkpoint can be empty when verified state was lost
        # mid-run; wait on what the rolled-back revision actually serves.
        serving = values.get("serving", {})
        rollback_checkpoint = checkpoint or serving.get("promotedCheckpointUri", "")
        # With no checkpoint anywhere there is no predictor to wait on in a
        # raw-checkpoint deployment; moderation and chat checks still run.
        if rollback_checkpoint:
            wait_predictor(self.cluster, values, rollback_checkpoint, self.config.release)
        wait_moderation(self.cluster, values, self.config.release)
        verify_chat(self.cluster, values, self.config.release)


def attempt_in_progress(state: ReleaseState) -> bool:
    values = state.values
    return bool(
        values.get("attempt") and not (values.get("failure") or values.get("pending_checkpoint"))
    )


def _verified_revision(status: dict, state: ReleaseState) -> int:
    """Drop verified-helm state that outlived a release recreation.

    The state ConfigMap survives a helm uninstall + reinstall, but the
    release's revision numbering restarts at 1: a verified_revision from
    the old generation then fails every restore with
    "release has no N version" instead of treating the release as
    unverified. A revision is trusted only while it could belong to this
    release generation's history.
    """
    recorded = int(state.values.get("verified_revision", 0))
    if not recorded:
        return 0
    live = int(status.get("version") or 0)
    generation = status.get("info", {}).get("first_deployed", "")
    stamped = state.values.get("verified_release", "")
    if recorded <= live and stamped in ("", generation):
        return recorded
    state.save(
        verified_revision=0,
        verified_checkpoint="",
        verified_manifest_sha256="",
        verified_training_digest="",
        verified_phase="",
        verified_release="",
    )
    return 0


def _verify_vector_store(cluster: Cluster, name: str) -> None:
    with cluster.forward("service/ogx-ai", OGX_PORT) as endpoint:
        stores = json.loads(request(endpoint + "/v1/vector_stores?limit=100"))
    if not any(store.get("name") == name for store in stores.get("data", [])):
        raise UpError(f"Seed did not publish the expected OGX vector store {name}.")


def _run_params(config: Config, storage: Storage) -> dict:
    dataset = storage.freeze_dataset(config.dataset_s3_key) if config.dataset_s3_key else ""
    uri = config.corpus_manifest_uri
    sha = config.corpus_manifest_sha256
    if not uri:
        uri, sha = storage.corpus_manifest()
    params = {
        "dataset_s3_key": dataset,
        "evaluate_reused_dataset": bool(config.dataset_s3_key),
        "corpus_manifest_uri": uri,
        "corpus_manifest_sha256": sha,
    }
    if config.values["sdg"]["teacher"]["enabled"]:
        params["wait_for_teacher_release"] = True
    return params


def _find_version(pipeline: Pipeline, compiled: CompiledPipeline) -> PipelineVersion | None:
    """find_version as a wait_for probe: a single transient DSPA connection
    error must not kill the up while the version registers."""
    try:
        return pipeline.find_version(compiled)
    except PipelineError as error:
        if error.retryable:
            return None
        raise


def _link_version_crs(cluster: Cluster, compiled: tuple[CompiledPipeline | None, ...]) -> None:
    """Stamp the k8s-store linkage onto helm-applied PipelineVersion CRs.

    The DSPA API server runs with its admission webhook disabled, so
    version CRs applied by helm never receive the pipeline-id label and
    owner reference the Kubernetes pipeline store matches on; without
    them ListPipelineVersions serves nothing and the up waits out its
    whole timeout for a version the store considers orphaned.
    """
    for entry in compiled:
        if not entry:
            continue
        uid = cluster.oc(
            "get", "pipeline", entry.pipeline_name, "-o", "jsonpath={.metadata.uid}"
        ).strip()
        cluster.oc(
            "patch",
            "pipelineversion",
            entry.version_name,
            "--type=merge",
            "-p",
            json.dumps(
                {
                    "metadata": {
                        "labels": {
                            PIPELINE_ID_LABEL: uid,
                            PIPELINE_NAME_LABEL: entry.pipeline_name,
                        },
                        "ownerReferences": [
                            {
                                "apiVersion": PIPELINE_API_VERSION,
                                "kind": "Pipeline",
                                "name": entry.pipeline_name,
                                "uid": uid,
                            }
                        ],
                    }
                }
            ),
        )


def _failure_message(pipeline: Pipeline, run_id: str, state: str) -> str:
    try:
        gate = pipeline.read_record(run_id, "gate.json") or {}
    except (PipelineError, UpError, BotoCoreError, ClientError):
        gate = {}
    verdict = gate.get("status")
    return f"KFP run {run_id} ended in {state}. Gate status: {verdict if verdict in ('reject', 'error') else 'unavailable'}."


def _promotion(
    pipeline: Pipeline,
    storage: Storage,
    run_id: str,
    model: str,
    *,
    rubric: str = STRICT_RUBRIC,
    checkpoint_run_id: str | None = None,
) -> tuple[str, str]:
    receipt = pipeline.read_record(run_id, "promotion.json")
    gate_bytes = pipeline.read_record_bytes(run_id, "gate.json")
    if not receipt or not gate_bytes:
        raise UpError(f"KFP run {run_id} did not publish its promotion evidence.")
    gate = parse_record(run_id, gate_bytes)
    return _validate_promotion(
        storage,
        run_id,
        model,
        receipt,
        gate,
        gate_bytes,
        rubric=rubric,
        checkpoint_run_id=checkpoint_run_id,
    )


def _validate_promotion(
    storage: Storage,
    run_id: str,
    model: str,
    receipt: dict,
    gate: dict,
    gate_bytes: bytes,
    *,
    rubric: str = STRICT_RUBRIC,
    checkpoint_run_id: str | None = None,
) -> tuple[str, str]:
    registry = receipt.get("registry") or {}
    uri = receipt.get("promoted_checkpoint_uri")
    candidate = receipt.get("candidate_manifest_sha256")
    if not (
        gate.get("policy") == RECEIPT_POLICY
        and gate.get("rubric_version", STRICT_RUBRIC) == rubric
        and gate.get("status") == "pass"
        and gate.get("passed") is True
        and candidate
        and candidate == gate.get("candidate_manifest_sha256")
        and hashlib.sha256(gate_bytes).hexdigest() == receipt.get("gate_sha256")
        and receipt.get("base_model") == gate.get("base_model") == model
        and receipt.get("base_revision") == gate.get("base_revision")
        and receipt.get("base_revision")
        and registry.get("required") is True
        and registry.get("version")
        and uri
    ):
        raise UpError(f"KFP run {run_id} published ineligible or inconsistent promotion evidence.")
    # The raw checkpoint belongs to the run itself, or — with in-place
    # reuse — to the declared origin run the whole run evaluated.
    checkpoint_owner = checkpoint_run_id or run_id
    if storage.check_checkpoint(uri, model) != f"pipeline-{checkpoint_owner}":
        raise UpError("Promotion URI is not bound to the submitted run.")
    _check_staged_manifest(storage, uri, candidate)
    return uri, candidate


def _validate_telecom_promotion(
    storage, run_id, model, receipt, gate, gate_bytes
) -> tuple[str, str]:
    registry = receipt.get("registry") or {}
    sha = receipt.get("candidate_manifest_sha256")
    uri = receipt.get("promoted_checkpoint_uri")
    if not (
        sha
        and sha == gate["manifest_sha256"]
        and hashlib.sha256(gate_bytes).hexdigest() == receipt.get("gate_sha256")
        and receipt.get("base_model") == gate["base_model"] == model
        and receipt.get("base_revision") == gate["base_revision"]
        and registry.get("required") is True
        and registry.get("version")
        and uri
    ):
        raise UpError("The Telecom QA promotion receipt does not match the gate.")
    if storage.check_checkpoint(uri, model) != f"pipeline-{run_id}":
        raise UpError("Promotion URI is not bound to the evaluation run.")
    _check_staged_manifest(storage, uri, sha)
    return uri, sha


def _is_raw_checkpoint(values: dict, uri: str) -> bool:
    return urlsplit(uri).path.startswith("/" + raw_checkpoint_prefix(values))


def report_message(uri: str, accuracy: float, minimum: int) -> str:
    outcome = "met" if accuracy >= minimum / SAMPLE_COUNT else "missed"
    return (
        f"Telecom QA accuracy {accuracy:.2%}. Demo target of {minimum}/{SAMPLE_COUNT} {outcome}. "
        f"Serving checkpoint {uri}."
    )


def _check_staged_manifest(storage: Storage, uri: str, expected: str) -> None:
    _, _, prefix = uri.removeprefix("s3://").partition("/")
    manifest = storage.read(f"{prefix.rstrip('/')}/{STAGED_MANIFEST}")
    if not manifest or hashlib.sha256(manifest).hexdigest() != expected:
        raise UpError("Staged manifest does not match the evaluated checkpoint digest.")


def _teacher_ack_name(run_id: str) -> str:
    return f"noka-teacher-released-{UUID(run_id).hex}"


def _wait_for_run_release(cluster: Cluster, run_id: str) -> None:
    trainer = f"osft-train-{run_id}"
    predictors = tuple(evaluation_predictor_name(run_id, role) for role in EVAL_PREDICTOR_ROLES)
    legacy_predictors = tuple(
        f"noka-eval-{role}-{UUID(run_id).hex}" for role in EVAL_PREDICTOR_ROLES
    )

    def released():
        if cluster.get("trainjob", trainer) or cluster.get("jobset", trainer):
            return False
        if any(
            cluster.get("pods", "", "-l", selector).get("items")
            for selector in (
                f"{RUN_LABEL}={run_id}",
                f"{JOBSET_LABEL}={trainer}",
            )
        ):
            return False
        return all(
            _predictor_released(cluster, predictor)
            for predictor in (*predictors, *legacy_predictors)
        )

    wait_for(f"GPU release for run {run_id}", released, GPU_RELEASE_TIMEOUT)
    cluster.delete("configmap", _teacher_ack_name(run_id))


def _predictor_released(cluster: Cluster, name: str) -> bool:
    deployment = f"{name}-predictor"
    if cluster.get("inferenceservice", name) or cluster.get("deployment", deployment):
        return False
    return not any(
        cluster.get("pods", "", "-l", selector).get("items")
        for selector in (f"{KSERVE_LABEL}={name}", f"app=isvc.{deployment}")
    )


def _wait_for_predictor_release(cluster: Cluster, values: dict) -> None:
    model = predictor_name(values)
    for workload in (model, f"{model}-tuned"):
        wait_for(
            f"GPU release for {workload}",
            lambda workload=workload: _predictor_released(cluster, workload),
            GPU_RELEASE_TIMEOUT,
        )


def _wait_for_pods(cluster: Cluster, labels: str, description: str) -> None:
    wait_for(
        description,
        lambda: not cluster.get("pods", "", "-l", labels).get("items"),
        GPU_RELEASE_TIMEOUT,
    )
