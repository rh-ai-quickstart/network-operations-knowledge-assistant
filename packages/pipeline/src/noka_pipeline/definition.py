"""KFP definition of the NOKA fine-tuning chain (APPENG-7105).

One pipeline runs the whole chain that used to be four manual/operator
steps, with the promotion gate INSIDE the pipeline (closes GAP-14):

    sdg -> osft TrainJob -> eval endpoints up -> evals + gate
        -> promote (only on a passed gate)     [exit handler: endpoints down]

- ``sdg`` regenerates ``sdg/sdg_output.jsonl`` against the shared
  in-cluster teacher (run-sdg's overwrite guards are quality gates, not
  idempotence guards, so repeated runs are safe).
- ``train`` applies a per-run TrainJob (``osft-train-<runId>``) and waits
  for it; the static chart TrainJob stays as the manual/no-pipeline path.
- ``eval endpoints up`` stands up the per-run serving path for the TUNED
  checkpoint (KServe InferenceService + fixed-name bridge Service +
  per-run BFF — see bootstrap.eval_endpoints) so the gate scores the
  checkpoint, not the deployed base model. The exit handler tears it
  down whether the run succeeds, fails, or is killed.
- ``evals`` runs both legs (lm-eval MCQ + RAGAS) against those endpoints,
  logs one MLflow run, and runs ``evals-gate``; a failed gate fails the
  step, so promotion is skipped — the pipeline's exit status IS the gate
  verdict.
- ``promote`` stages the checkpoint from the raw S4 prefix into the
  gated ``models/`` prefix (S4 server-side copy) and registers it in the
  platform MLflow model registry.

Configuration split: what model and stack the pipeline targets (images,
base model, teacher, serving shape, MLflow endpoints) is baked from
chart values at COMPILE time — changing it regenerates the manifest
(``make pipelines-compile``); how hard one run trains (epochs, batch
size, learning rate, unfreeze ratio) is a per-run pipeline parameter.
The pipeline's own name, the per-step wall-clock caps, and the gate
thresholds are chart values too (``pipelines.*``, ``evals.job.judge.*``)
— see the knob audit in this package's README.

Run-scoped steps read the KFP run label through the Kubernetes Downward
API. The kubelet expands it in command and args, including the eval step's
positional shell arguments. The run pods use
the DSPA's own ``pipeline-runner-<dspa>`` service account; the RBAC those
steps need (TrainJob/InferenceService/Deployment/Service + MLflow edit)
is granted by chart/templates/pipeline-rbac.yaml.
"""

import dataclasses
import json
from dataclasses import dataclass

from kfp import dsl
from kfp.kubernetes import (
    set_image_pull_policy,
    set_timeout,
    use_config_map_as_volume,
    use_field_path_as_env,
    use_secret_as_env,
)

PIPELINE_NAME = "noka-fine-tuning"
# Client.get_pipeline_id filters on display_name, not the CR name —
# trigger.py and compile.py must agree on this single source.
PIPELINE_DISPLAY_NAME = "NOKA fine-tuning chain"

RUN_ID_ENV = "NOKA_PIPELINE_RUN_ID"
RUN_ID_FIELD = "metadata.labels['pipeline/runid']"
RUN_ID = f"$({RUN_ID_ENV})"

# Object names shared with the chart (bootstrap.eval_endpoints owns the scheme).
BRIDGE_SERVICE_URL = "http://noka-tuned-llm"
EVAL_BFF_URL = f"http://noka-eval-bff-{RUN_ID}:8000"
OGX_EMBEDDING_API_URL = "http://ogx-ai:8321/v1"

# Secrets/ConfigMaps the chart renders that the steps mount.
S4_CREDENTIALS_SECRET = "s4-credentials"
HF_TOKEN_SECRET = "hf-token"
MLFLOW_CA_CONFIG_MAP = "noka-pipeline-service-ca"
MLFLOW_CA_MOUNT_PATH = "/etc/mlflow-ca"

# Gate-contract env names (packages/evals/src/evals/gate.py reads them;
# no cross-package import — the pipeline image is not an evals dep).
JUDGE_REQUIRED_ENV = "EVAL_JUDGE_REQUIRED"
JUDGE_CORRECTNESS_THRESHOLD_ENV = "EVAL_JUDGE_CORRECTNESS_THRESHOLD"
JUDGE_REFUSAL_THRESHOLD_ENV = "EVAL_JUDGE_REFUSAL_THRESHOLD"


@dataclass(frozen=True)
class StepTimeouts:
    """Step wall-clock caps in seconds: each step pod carries its cap as
    ``activeDeadlineSeconds``, enforced by the kubelet — a wedged step's
    pod is killed and the step fails instead of running forever. On the
    train leg the killed pod is the ``launch-trainjob`` launcher: the
    TrainJob it applied keeps running past the cap (bootstrap/trainjob.py
    design), so the train cap bounds the wait, not the workload. Only
    the sdg default mirrors a chart Job deadline (4h, incl. the teacher
    wait); the chart TrainJob sets no deadline of its own and the eval
    Job's is 10800s, so training/evals are pipeline-only caps.
    Per-deployment overrides come from the ``pipelines.timeouts`` chart
    values via compile.py."""

    sdg: int = 14400
    train: int = 43200
    evals: int = 14400
    endpoints: int = 7200
    promote: int = 1800

    def __post_init__(self):
        # K8s rejects a non-positive activeDeadlineSeconds only at pod
        # admission. Iterating dataclasses.fields keeps the check
        # covering every field — a hardcoded name list would silently
        # lose a future field's positivity check.
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value <= 0:
                raise ValueError(
                    f"StepTimeouts.{field.name} must be a positive number of seconds, got {value}"
                )


# S4 client literals (the chart's noka.s4Env shape).
S4_ENDPOINT = "http://s4:7480"
S4_SECURE = "false"
# Helm substitutes the mode into the eval endpoint CLI argument at render time.
KSERVE_DEPLOYMENT_MODE_ARG = "--kserve-deployment-mode=NOKA_KSERVE_DEPLOYMENT_MODE"


@dataclass(frozen=True)
class PipelineImages:
    """Container images, resolved from chart values at compile time."""

    bootstrap: str
    evals: str
    bff: str
    trainer: str
    vllm: str


@dataclass(frozen=True)
class PipelineConfig:
    """Compile-time configuration baked into the pipeline manifest.

    Single source of truth is chart/values.yaml — compile.py builds this
    from the rendered values, so a value change is one edit plus
    ``make pipelines-compile``. ``vllm_args``/``vllm_resources``/
    ``gpu_tolerations`` describe serving the BASE model's checkpoint and
    follow the chart's per-model values convention (a non-gpt-oss base
    model brings its own args — ``--tool-call-parser openai`` is
    gpt-oss-only). ``hf_token_secret`` names the mounted HF token Secret
    when the chart created one (values serving.hfToken), else None.
    ``name``/``step_timeouts`` carry the chart's ``pipelines.*`` values;
    the judge thresholds mirror ``evals.job.judge.*``.
    """

    images: PipelineImages
    base_model: str
    bucket: str
    train_data_s3_key: str
    teacher_url: str
    teacher_model: str
    sdg_wait_seconds: str
    mlflow_tracking_uri: str
    mlflow_workspace: str
    mlflow_experiment: str
    embedding_model: str = ""
    sdg_max_completions: int = 0
    ragas_judge_url: str = ""
    ragas_judge_model: str = ""
    vector_store_name: str = "noc-corpus"
    checkpoint_s3_prefix: str = "checkpoints"
    trainer_resources: dict | None = None
    vllm_args: list[str] | None = None
    vllm_resources: dict | None = None
    gpu_tolerations: list[dict] | None = None
    endpoints_wait_seconds: float = 1800.0
    hf_token_secret: str | None = None
    # Chart value pipelines.pipelineName (the constant is the packaged default).
    name: str = PIPELINE_NAME
    step_timeouts: StepTimeouts = StepTimeouts()
    # evals.job.judge.* values; None/empty = the gate's packaged defaults.
    judge_correctness_threshold: str | None = None
    judge_refusal_threshold: str | None = None

    def checkpoint_s3_uri(self) -> str:
        """Raw S4 prefix the TrainJob uploads to (bootstrap's sanitized
        base-model layout), with the run id left as a launcher
        placeholder — substituted in args at runtime."""
        sanitized_base = self.base_model.replace("/", "_")
        return f"s3://{self.bucket}/{self.checkpoint_s3_prefix}/{sanitized_base}/pipeline-{RUN_ID}"

    def training_data_uri(self) -> str:
        return f"s3://{self.bucket}/{self.train_data_s3_key}"


def _s4_env(task: dsl.PipelineTask, bucket: str) -> None:
    """S4 client env: literals + the shared s4-credentials Secret."""
    task.set_env_variable("S4_ENDPOINT", S4_ENDPOINT)
    task.set_env_variable("S4_SECURE", S4_SECURE)
    task.set_env_variable("S4_BUCKET", bucket)
    use_secret_as_env(
        task,
        secret_name=S4_CREDENTIALS_SECRET,
        secret_key_to_env={
            "AWS_ACCESS_KEY_ID": "S4_ACCESS_KEY",
            "AWS_SECRET_ACCESS_KEY": "S4_SECRET_KEY",
        },
    )


def _mlflow_env(task: dsl.PipelineTask, config: PipelineConfig) -> None:
    """Platform-MLflow env + the service-serving CA ConfigMap volume."""
    task.set_env_variable("MLFLOW_TRACKING_URI", config.mlflow_tracking_uri)
    task.set_env_variable("MLFLOW_WORKSPACE", config.mlflow_workspace)
    task.set_env_variable("MLFLOW_EXPERIMENT", config.mlflow_experiment)
    # Per-connection CA (NOT SSL_CERT_FILE — see common/mlflow.py).
    task.set_env_variable("MLFLOW_CA_FILE", f"{MLFLOW_CA_MOUNT_PATH}/service-ca.crt")
    use_config_map_as_volume(
        task, config_map_name=MLFLOW_CA_CONFIG_MAP, mount_path=MLFLOW_CA_MOUNT_PATH
    )


def _hf_token(task: dsl.PipelineTask, config: PipelineConfig) -> None:
    """HF token only when the chart mounted one (lm-eval pulls its
    dataset; the token never reaches workloads that don't need it)."""
    if config.hf_token_secret:
        use_secret_as_env(
            task, secret_name=config.hf_token_secret, secret_key_to_env={"HF_TOKEN": "HF_TOKEN"}
        )


# Mirrors chart/templates/eval-job.yaml; $1 BFF URL, $2 run id, $3 gate-report
# path are positional args the kubelet expands. evals-gate's exit code is the
# gate verdict: a failed gate fails this step, so promotion is skipped.
EVALS_SCRIPT = """\
set -e
cd /app
echo "== lm-eval (telecom MCQ, tuned checkpoint) =="
BASE_URL="$MODEL_URL" MODEL_NAME="$MODEL_NAME" \
  OUTPUT_DIR=eval-results/lm-eval-tuned ./run_lm_eval.sh
echo "== RAGAS (RAG quality, tuned checkpoint) =="
evals-ragas \
  --bff-url "$1" \
  --questions /app/fixtures/noc_questions.jsonl \
  --output eval-results/ragas.json
echo "== Log gating metrics to MLflow =="
evals-mlflow-log \
  --lm-eval eval-results/lm-eval-tuned/results.json \
  --ragas eval-results/ragas.json \
  --experiment "$MLFLOW_EXPERIMENT" \
  --run-name "evals-$2"
echo "== Promotion gate (tuned checkpoint) =="
evals-gate \
  --experiment "$MLFLOW_EXPERIMENT" \
  --run-name "evals-$2" \
  --output "$3"
"""


def build_fine_tuning_pipeline(config: PipelineConfig):
    """Factory: the @dsl.pipeline for one compiled configuration.

    ContainerSpec images must be definition-time literals, so the
    component functions close over this call's config; the returned
    pipeline is compiled (compile.py) into the chart's checked-in
    Pipeline/PipelineVersion manifest.
    """
    images = config.images
    checkpoint_uri = config.checkpoint_s3_uri()

    @dsl.container_component
    def sdg(dataset_s3_key: str, training_key: dsl.OutputPath(str)):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "run-sdg"],
            args=[
                "--reuse-key",
                dataset_s3_key,
                "--output-key-path",
                training_key,
                "--generated-key",
                config.train_data_s3_key,
            ],
        )

    @dsl.container_component
    def osft_train(
        training_key: str,
        epochs: int = 3,
        effective_batch_size: int = 32,
        learning_rate: str = "1.0e-4",
        unfreeze_rank_ratio: str = "0.25",
    ):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "launch-trainjob"],
            args=[
                "--run-id",
                RUN_ID,
                "--trainer-image",
                images.trainer,
                "--base-model",
                config.base_model,
                "--bucket",
                config.bucket,
                "--train-data-s3-key",
                training_key,
                "--checkpoint-s3-prefix",
                config.checkpoint_s3_prefix,
                "--unfreeze-rank-ratio",
                unfreeze_rank_ratio,
                "--epochs",
                epochs,
                "--effective-batch-size",
                effective_batch_size,
                "--learning-rate",
                learning_rate,
                "--resources-json",
                json.dumps(config.trainer_resources or {}),
            ],
        )

    @dsl.container_component
    def eval_endpoints_up():
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "eval-endpoints", "up"],
            args=[
                "--run-id",
                RUN_ID,
                "--base-model",
                config.base_model,
                "--checkpoint-s3-uri",
                checkpoint_uri,
                "--bucket",
                config.bucket,
                "--bootstrap-image",
                images.bootstrap,
                "--vllm-image",
                images.vllm,
                KSERVE_DEPLOYMENT_MODE_ARG,
                "--bff-image",
                images.bff,
                "--vector-store-name",
                config.vector_store_name,
                "--vllm-args-json",
                json.dumps(config.vllm_args),
                "--resources-json",
                json.dumps(config.vllm_resources or {}),
                "--tolerations-json",
                json.dumps(config.gpu_tolerations or []),
                "--wait-seconds",
                str(config.endpoints_wait_seconds),
            ],
        )

    @dsl.container_component
    def evals(gate_report: dsl.Output[dsl.Artifact]):
        return dsl.ContainerSpec(
            image=images.evals,
            command=["/bin/sh", "-c", EVALS_SCRIPT, "--", EVAL_BFF_URL, RUN_ID, gate_report.path],
        )

    @dsl.container_component
    def promote(gate_report: dsl.Input[dsl.Artifact]):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "promote-checkpoint"],
            args=[
                "--checkpoint-s3-uri",
                checkpoint_uri,
                "--gate-report",
                gate_report.path,
                "--base-model",
                config.base_model,
                "--checkpoint-name",
                f"pipeline-{RUN_ID}",
                "--training-data",
                config.training_data_uri(),
            ],
        )

    @dsl.container_component
    def eval_endpoints_down(dataset_s3_key: str):
        return dsl.ContainerSpec(
            image=images.bootstrap,
            command=["python", "-m", "bootstrap", "eval-endpoints", "down"],
            args=[
                "--run-id",
                RUN_ID,
                "--cleanup-trainer",
                "--development-dataset",
                dataset_s3_key,
            ],
        )

    @dsl.pipeline(
        name=config.name,
        display_name=PIPELINE_DISPLAY_NAME,
        description=(
            "SDG -> OSFT TrainJob -> per-run eval endpoints -> evals + "
            "promotion gate -> MLflow registry promotion"
        ),
    )
    def fine_tuning(
        dataset_s3_key: str = "",
        epochs: int = 3,
        effective_batch_size: int = 32,
        learning_rate: str = "1.0e-4",
        unfreeze_rank_ratio: str = "0.25",
    ):
        # Caching off — a cache-hit teardown would skip the delete and leak the GPU.
        teardown = eval_endpoints_down(dataset_s3_key=dataset_s3_key)
        teardown.set_caching_options(False)
        set_image_pull_policy(teardown, "Always")
        with dsl.ExitHandler(exit_task=teardown):
            sdg_task = sdg(dataset_s3_key=dataset_s3_key)
            # Stable dev tag is re-pushed on rebuilds; without Always a node
            # that cached the older build runs stale code.
            set_image_pull_policy(sdg_task, "Always")
            sdg_task.set_env_variable("VLLM_API_BASE", config.teacher_url)
            sdg_task.set_env_variable("TEACHER_MODEL", config.teacher_model)
            sdg_task.set_env_variable("SDG_WAIT_SECONDS", config.sdg_wait_seconds)
            if config.sdg_max_completions:
                sdg_task.set_env_variable(
                    "SDG_MAX_COMPLETIONS_PER_PROMPT", str(config.sdg_max_completions)
                )
            _s4_env(sdg_task, config.bucket)
            sdg_task.set_caching_options(False)
            set_timeout(sdg_task, config.step_timeouts.sdg)

            train_task = osft_train(
                training_key=sdg_task.outputs["training_key"],
                epochs=epochs,
                effective_batch_size=effective_batch_size,
                learning_rate=learning_rate,
                unfreeze_rank_ratio=unfreeze_rank_ratio,
            )
            train_task.set_caching_options(False)
            set_image_pull_policy(train_task, "Always")
            set_timeout(train_task, config.step_timeouts.train)
            train_task.after(sdg_task)

            with dsl.If(dataset_s3_key == "", name="evaluate-and-promote"):
                up_task = eval_endpoints_up()
                up_task.set_caching_options(False)
                set_image_pull_policy(up_task, "Always")
                set_timeout(up_task, config.step_timeouts.endpoints)
                up_task.after(train_task)

                evals_task = evals()
                evals_task.set_env_variable("MODEL_URL", BRIDGE_SERVICE_URL)
                evals_task.set_env_variable("MODEL_NAME", config.base_model)
                evals_task.set_env_variable(
                    "EVAL_MODEL_API_URL", config.ragas_judge_url or f"{BRIDGE_SERVICE_URL}/v1"
                )
                evals_task.set_env_variable(
                    "EVAL_MODEL_NAME", config.ragas_judge_model or config.base_model
                )
                if config.embedding_model:
                    evals_task.set_env_variable("EVAL_EMBEDDING_API_URL", OGX_EMBEDDING_API_URL)
                    evals_task.set_env_variable("EVAL_EMBEDDING_MODEL", config.embedding_model)
                evals_task.set_env_variable("LM_EVAL_CMD", "lm_eval")
                evals_task.set_env_variable("HF_HOME", "/app/hf-cache")
                # The judge leg is eval-Job-only so far; the run gates composite-only.
                # Drop this when the judge leg lands in the pipeline.
                evals_task.set_env_variable(JUDGE_REQUIRED_ENV, "false")
                if config.judge_correctness_threshold:
                    evals_task.set_env_variable(
                        JUDGE_CORRECTNESS_THRESHOLD_ENV, config.judge_correctness_threshold
                    )
                if config.judge_refusal_threshold:
                    evals_task.set_env_variable(
                        JUDGE_REFUSAL_THRESHOLD_ENV, config.judge_refusal_threshold
                    )
                _mlflow_env(evals_task, config)
                _hf_token(evals_task, config)
                evals_task.set_caching_options(False)
                set_image_pull_policy(evals_task, "Always")
                set_timeout(evals_task, config.step_timeouts.evals)
                evals_task.after(up_task)

                promote_task = promote(gate_report=evals_task.outputs["gate_report"])
                _s4_env(promote_task, config.bucket)
                _mlflow_env(promote_task, config)
                promote_task.set_caching_options(False)
                set_image_pull_policy(promote_task, "Always")
                set_timeout(promote_task, config.step_timeouts.promote)

                for task in (up_task, evals_task, promote_task):
                    use_field_path_as_env(task, RUN_ID_ENV, RUN_ID_FIELD)

        for task in (train_task, teardown):
            use_field_path_as_env(task, RUN_ID_ENV, RUN_ID_FIELD)

    return fine_tuning
